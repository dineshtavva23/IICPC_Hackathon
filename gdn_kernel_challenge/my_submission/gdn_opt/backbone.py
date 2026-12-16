"""Our Qwen3.5-0.8B backbone (part 2).

Same model as gdnbench/model.py, restructured for speed:
  * Fused projections: per Gated DeltaNet layer one matmul for in_proj_qkv | z | b | a, per attention layer one for
    q | k | v, per MLP one for gate | up. Weights are concatenated once in __init__ (not timed).
  * Compute dtype: fp16 on GPUs without bf16 tensor cores (compute capability < 8.0, e.g. T4), bf16 otherwise. The
    residual stream is kept in fp32; norms are computed in fp32. Residual add + RMSNorm and silu(gate) * up are fused
    Triton kernels (gdn_opt/fused.py).
  * Our part-1 kernels for the five slots (gdn_opt/*).
  * Decode: one step is written with static shapes only (position, attention mask and cache writes all live on the
    GPU), so after the first (eager) step of a batch it is captured once in a CUDA graph and replayed. The graph and
    the cache buffers are reused while batch size and max_len stay the same.
  * Decode attention runs over the whole preallocated cache with a boolean mask of the filled positions, and puts
    the query heads of each KV group in SDPA's query-length dimension (no GQA copy of the cache).
  * Prefill runs in batch slices of at most PREFILL_TOKENS tokens, which bounds activation memory for large B x T.
  * Batch-1 decode reads int8 weights (gdn_opt/qlinear.py), half the bytes of fp16: the layer matrices with one
    fp32 scale per 64 inputs per output (split-K GEMV), the output head (248,320 x 1024) with one scale per
    vocabulary row. Prefill and batched decode keep fp16/bf16.
"""
import torch
import torch.nn.functional as F

from .conv import conv1d_decode, conv1d_prefill
from .fused import add_rmsnorm, silu_mul
from .gdn_decode import gdn_decode
from .gdn_prefill import gdn_prefill
from .qlinear import linear_w8, linear_w8g, linear_w8g_mm, quantize, quantize_g
from .rmsnorm import gated_rmsnorm

PREFILL_TOKENS = 16384
STATE_DTYPE = torch.float16   # GDN recurrent state in the decode cache (math stays fp32; halves state traffic)
W8_DECODE = True             # decode step: grouped int8 weight-only projections and MLPs (qlinear.py)
W8_MAX_BATCH = 1             # ... for decode batches up to this size (B > 1 uses the tensor-core kernel)
COMPUTE_DTYPE = None         # None: fp16 below compute capability 8.0 (no bf16 tensor cores), bf16 otherwise.
                             # Tools set torch.bfloat16 to test the bf16 path (the L4 scoring GPU's) on a T4.
HEAD_GEMV = "int8"           # batch-1 decode output head through our GEMV: "int8" (per-row scales), "fp16" (transposed copy) or None


def _rms_zc(x, w1, eps, dt):
    """Qwen3.5 zero-centred RMSNorm, in fp32: x / rms(x) * (1 + w). w1 = 1 + w, precomputed in fp32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w1).to(dt)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Backbone:
    def __init__(self, weights, dims):
        d = self.d = dims
        W = weights
        dev = W["embed_tokens.weight"].device
        self.dt = dt = COMPUTE_DTYPE or (torch.float16 if torch.cuda.get_device_capability(dev) < (8, 0)
                                         else torch.bfloat16)
        cvt = lambda t: t.to(dt).contiguous()                                   # noqa: E731
        one_plus = lambda t: (1.0 + t.float()).contiguous()                      # noqa: E731
        self.embed = cvt(W["embed_tokens.weight"])
        self.final_norm = one_plus(W["norm.weight"])
        self.C = d.conv_dim
        self.Z = d.lin_heads * d.lin_dv
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(type=t, in_norm=one_plus(W[p + "input_layernorm.weight"]),
                     post_norm=one_plus(W[p + "post_attention_layernorm.weight"]),
                     gate_up=cvt(torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]])),
                     down=cvt(W[p + "mlp.down_proj.weight"]))
            if t == "linear_attention":
                q = p + "linear_attn."
                L.update(w_in=cvt(torch.cat([W[q + "in_proj_qkv.weight"], W[q + "in_proj_z.weight"],
                                             W[q + "in_proj_b.weight"], W[q + "in_proj_a.weight"]])),
                         out=cvt(W[q + "out_proj.weight"]),
                         conv_w=cvt(W[q + "conv1d.weight"].squeeze(1)),
                         A_log=W[q + "A_log"].float().contiguous(),
                         dt_bias=W[q + "dt_bias"].float().contiguous(),
                         norm_w=W[q + "norm.weight"].float().contiguous())
            else:
                q = p + "self_attn."
                L.update(w_qkv=cvt(torch.cat([W[q + "q_proj.weight"], W[q + "k_proj.weight"], W[q + "v_proj.weight"]])),
                         o=cvt(W[q + "o_proj.weight"]),
                         q_norm=one_plus(W[q + "q_norm.weight"]), k_norm=one_plus(W[q + "k_norm.weight"]))
            self.layers.append(L)
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=dev)
                                                / d.rotary_dim))
        self.w8 = {}                # id(fp16 weight) -> (int8 weight, group scales), used by the batch-1 decode step
        if W8_DECODE:
            for L in self.layers:
                for k in ("w_in", "out", "gate_up", "down", "w_qkv", "o"):
                    if k in L:
                        self.w8[id(L[k])] = quantize_g(L[k])
        self.head_t = None          # transposed output head for the batch-1 GEMV
        if HEAD_GEMV == "int8":
            self.head_t = quantize(self.embed)
        elif HEAD_GEMV == "fp16":
            self.head_t = (self.embed.t().contiguous(), None)
        self.dev = dev
        self.key = None             # (B, max_len) of the current buffers / graph
        self.graph = None

    # ------------------------------------------------------------------ buffers
    def _alloc(self, B, max_len):
        d, dev, dt = self.d, self.dev, self.dt
        self.key, self.graph, self.graph_out = (B, max_len), None, None
        self.conv = {i: torch.empty(B, self.C, d.conv_k, device=dev, dtype=dt) for i in d.gdn_layers}
        self.ssm = {i: torch.empty(B, d.lin_heads, d.lin_dk, d.lin_dv, device=dev, dtype=STATE_DTYPE)
                    for i in d.gdn_layers}
        self.kc = {i: torch.zeros(B, d.n_kv_heads, max_len, d.head_dim, device=dev, dtype=dt) for i in d.attn_layers}
        self.vc = {i: torch.zeros_like(self.kc[i]) for i in d.attn_layers}
        self.mask = torch.zeros(max_len, device=dev, dtype=torch.bool)
        self.pos = torch.zeros(1, device=dev, dtype=torch.long)
        self.ids = torch.zeros(B, device=dev, dtype=torch.long)

    def _rope(self, pos_f):
        freqs = pos_f[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dt), emb.sin().to(self.dt)

    def _apply_rope(self, x, cos, sin):
        rd = self.d.rotary_dim
        xr = x[..., :rd]
        return torch.cat((xr * cos + _rotate_half(xr) * sin, x[..., rd:]), dim=-1)

    def _lin(self, x, w, w8):
        """x @ w^T; with w8 (batch-1 decode) through the grouped int8 copy of w if there is one."""
        q = self.w8.get(id(w)) if w8 else None
        if q is None:
            return F.linear(x, w)
        return linear_w8g(x, *q) if x.numel() == x.shape[-1] else linear_w8g_mm(x, *q)

    def _mlp(self, L, h, x, w8=False):
        """h += x; returns the MLP output for the new h (to be added by the next add_rmsnorm)."""
        y = add_rmsnorm(h, x, L["post_norm"], self.d.eps, self.dt)
        return self._lin(silu_mul(self._lin(y, L["gate_up"], w8)), L["down"], w8)

    def _split_gdn(self, p):
        """Views (no copies) of the fused projection output: our kernels take the row stride."""
        C, Z, H = self.C, self.Z, self.d.lin_heads
        return p[..., :C], p[..., C:C + Z], p[..., C + Z:C + Z + H], p[..., C + Z + H:]

    def _gnorm(self, o, z, L):
        """gated_rmsnorm over rows of 128 (token, head); z is the strided view from _split_gdn."""
        d = self.d
        return gated_rmsnorm(o.reshape(-1, d.lin_dv), z, L["norm_w"], d.eps, z_heads=d.lin_heads,
                             z_stride=z.stride(-2))

    def _attn_proj(self, L, x, shape, w8=False):
        d = self.d
        nq, nk = d.n_heads * 2 * d.head_dim, d.n_kv_heads * d.head_dim
        p = self._lin(x, L["w_qkv"], w8)
        qg = p[..., :nq].reshape(*shape, d.n_heads, 2 * d.head_dim)
        q, gate = qg[..., :d.head_dim], qg[..., d.head_dim:].reshape(*shape, -1)
        q = _rms_zc(q, L["q_norm"], d.eps, self.dt)
        k = _rms_zc(p[..., nq:nq + nk].reshape(*shape, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps, self.dt)
        v = p[..., nq + nk:].reshape(*shape, d.n_kv_heads, d.head_dim).to(self.dt)   # p may be fp32 (int8 path)
        return q, k, v, gate

    # ------------------------------------------------------------------ prefill
    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        if self.key != (B, max_len):
            self.key = self.graph = None           # free the previous batch's buffers before allocating new ones
            self.conv = self.ssm = self.kc = self.vc = None
            self._alloc(B, max_len)
        self.mask.zero_()
        self.mask[:T] = True
        self.pos.fill_(T)
        cos, sin = self._rope(torch.arange(T, device=self.dev, dtype=torch.float))
        step = max(1, PREFILL_TOKENS // T)
        out = [self._prefill_rows(input_ids[s:s + step], slice(s, min(B, s + step)), cos, sin)
               for s in range(0, B, step)]
        return torch.cat(out) if len(out) > 1 else out[0]

    def _prefill_rows(self, ids, rows, cos, sin):
        d, dt = self.d, self.dt
        B, T = ids.shape
        h = F.embedding(ids, self.embed).float()                                 # fp32 residual stream
        x = None                                                                 # pending residual update
        for i, L in enumerate(self.layers):
            x = add_rmsnorm(h, x, L["in_norm"], d.eps, dt)
            if L["type"] == "linear_attention":
                qkv, z, b, a = self._split_gdn(F.linear(x, L["w_in"]))
                qkv, conv_state = conv1d_prefill(qkv, L["conv_w"])
                o, ssm = gdn_prefill(qkv, a, b, L["A_log"], L["dt_bias"])
                self.conv[i][rows] = conv_state
                self.ssm[i][rows] = ssm
                y = self._gnorm(o, z, L)
                x = F.linear(y.reshape(B, T, -1), L["out"])
            else:
                q, k, v, gate = self._attn_proj(L, x, (B, T))
                q = self._apply_rope(q.transpose(1, 2), cos, sin)
                k = self._apply_rope(k.transpose(1, 2), cos, sin)
                v = v.transpose(1, 2)
                self.kc[i][rows, :, :T] = k
                self.vc[i][rows, :, :T] = v
                rep = d.n_heads // d.n_kv_heads
                o = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                                   is_causal=True, scale=d.head_dim ** -0.5)
                x = F.linear(o.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate), L["o"])
            x = self._mlp(L, h, x)
        y = add_rmsnorm(h[:, -1].contiguous(), x[:, -1].contiguous(), self.final_norm, d.eps, dt)
        return F.linear(y, self.embed)

    # ------------------------------------------------------------------ decode
    def _step(self):
        """One decode step with static shapes: reads self.ids and self.pos, updates every cache in place."""
        d, dt = self.d, self.dt
        B = self.ids.shape[0]
        pos = self.pos
        cos, sin = self._rope(pos.float())                                       # [1, rd]
        self.mask.index_fill_(0, pos, True)
        h = F.embedding(self.ids, self.embed).float()                            # [B, hidden] fp32
        rep = d.n_heads // d.n_kv_heads
        w8 = B <= W8_MAX_BATCH
        x = None
        for i, L in enumerate(self.layers):
            x = add_rmsnorm(h, x, L["in_norm"], d.eps, dt)
            if L["type"] == "linear_attention":
                qkv, z, b, a = self._split_gdn(self._lin(x, L["w_in"], w8))
                qkv = conv1d_decode(qkv, self.conv[i], L["conv_w"])
                o = gdn_decode(qkv, a, b, L["A_log"], L["dt_bias"], self.ssm[i])
                y = self._gnorm(o, z, L)
                x = self._lin(y.reshape(B, -1), L["out"], w8)
            else:
                q, k, v, gate = self._attn_proj(L, x, (B,), w8)
                q = self._apply_rope(q[:, :, None], cos, sin)                    # [B, nH, 1, hd]
                k = self._apply_rope(k[:, :, None], cos, sin)
                self.kc[i].index_copy_(2, pos, k)
                self.vc[i].index_copy_(2, pos, v[:, :, None])
                # one query token: the `rep` query heads of a KV group attend to the same keys, so they go in
                # SDPA's query-length dimension instead of copying the cache `rep` times
                o = F.scaled_dot_product_attention(q.reshape(B, d.n_kv_heads, rep, d.head_dim), self.kc[i],
                                                   self.vc[i], attn_mask=self.mask[None, None, None],
                                                   scale=d.head_dim ** -0.5)
                x = self._lin(o.reshape(B, -1) * torch.sigmoid(gate).to(dt), L["o"], w8)
            x = self._mlp(L, h, x, w8)
        self.pos.add_(1)
        y = add_rmsnorm(h, x, self.final_norm, d.eps, dt)
        return linear_w8(y, *self.head_t) if (self.head_t is not None and B == 1) else F.linear(y, self.embed)

    @torch.no_grad()
    def decode(self, input_ids):
        self.ids.copy_(input_ids)
        if self.graph is not None:
            self.graph.replay()
            return self.graph_out.clone()
        out = self._step()                     # first step of these shapes: eager (also compiles / warms up)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):              # records the step; nothing runs until replay()
            self.graph_out = self._step()
        self.graph = g
        return out
