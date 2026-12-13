"""Time each gdn_prefill kernel on its own, plus kernel-A variants (run from gdn_kernel_challenge/).

A variants: GRAM_LOWP (fp16 tensor-core Gram matrices) and SKIP_INV (no inverse: timing only, wrong results).
"""
import os
import sys

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "my_submission"))
from gdn_opt import gdn_prefill as gp  # noqa: E402

H, D = 16, 128


def ms(fn, n=20):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


for B, T in [(1, 4096), (8, 512)]:
    torch.manual_seed(0)
    qkv = torch.randn(B, T, 3 * H * D, device="cuda", dtype=torch.float16)
    a = torch.randn(B, T, H, device="cuda", dtype=torch.float16)
    b = torch.randn(B, T, H, device="cuda", dtype=torch.float16)
    A_log, dt_bias = torch.randn(H, device="cuda"), torch.randn(H, device="cuda")
    NT = triton.cdiv(T, gp.BT)
    inv = torch.empty(B * H, NT, gp.BT, gp.BT, device="cuda")
    attn = torch.empty(B * H, NT, gp.BT, gp.BT, device="cuda", dtype=torch.float16)
    vec = torch.empty(B * H, NT, 4, gp.BT, device="cuda")
    print(f"B={B} T={T}")
    ref = None
    for gl, si in [(False, False), (True, False), (False, True), (True, True)]:
        def run_a():
            return gp._chunk_a_kernel[(NT, B * H)](qkv, a, b, A_log, dt_bias, inv, attn, vec, T, NT, D ** -0.5,
                                                   H=H, D=D, BT=gp.BT, BK=gp.BK, GRAM_LOWP=gl, SKIP_INV=si,
                                                   num_warps=gp.A_WARPS, num_stages=1)
        k = run_a()
        t = ms(run_a)
        if ref is None:
            ref = inv.clone()
        e = (inv - ref).abs().max().item()
        print(f"  A gram_lowp={gl:d} skip_inv={si:d}: {t:6.3f} ms  inv diff {e:.1e}  regs {k.n_regs} spills {k.n_spills}")
    parts = gp._prep(qkv, a, b, A_log, dt_bias)
    t_prep = ms(lambda: gp._prep(qkv, a, b, A_log, dt_bias))
    t_scan = ms(lambda: gp._scan(qkv, H, parts))
    u, w, qd, kd, at, cd = parts
    hst = torch.empty(B * H, NT, D, D, dtype=u.dtype, device="cuda")
    vn = torch.empty_like(u)
    st = torch.empty(B, H, D, D, device="cuda")
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device="cuda")
    t_h = ms(lambda: gp._chunk_h_kernel[(D // gp.BV, B * H)](u, w, kd, cd, hst, vn, st, NT, H=H, D=D, BT=gp.BT,
                                                               BV=gp.BV, LOWP=gp.LOWP, num_warps=gp.SCAN_WARPS,
                                                               num_stages=1))
    t_o = ms(lambda: gp._chunk_o_kernel[(NT, B * H, D // gp.BVO)](qd, at, hst, vn, o, T, NT, H=H, D=D, BT=gp.BT,
                                                                    BV=gp.BVO, LOWP=gp.LOWP, num_warps=gp.O_WARPS,
                                                                    num_stages=1))
    for st_ in (2, 3):
        try:
            t2 = ms(lambda: gp._chunk_h_kernel[(D // gp.BV, B * H)](u, w, kd, cd, hst, vn, st, NT, H=H, D=D,
                                                                      BT=gp.BT, BV=gp.BV, LOWP=gp.LOWP,
                                                                      num_warps=gp.SCAN_WARPS, num_stages=st_))
            print(f"  h with num_stages={st_}: {t2:6.3f} ms")
        except Exception as ex:  # noqa: BLE001
            print(f"  h with num_stages={st_}: {type(ex).__name__}: {str(ex)[:80]}")
    print(f"  prep (A+uw) {t_prep:6.3f}  scan (h+o) {t_scan:6.3f}  |  h {t_h:6.3f}  o {t_o:6.3f} ms")
