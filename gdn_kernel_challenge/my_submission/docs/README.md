# One-page descriptions (required for scoring)

One PDF per optimized kernel, plus one for the backbone. **An optimized kernel without its PDF is scored as baseline.**

- `conv1d_prefill.pdf`, `conv1d_decode.pdf`, `gdn_prefill.pdf`, `gdn_decode.pdf`, `gated_rmsnorm.pdf`
- `backbone.pdf` (if we submit a Backbone)

Each one is a hard one page and describes only the final version:
- what it computes, and the shapes it is specialized for
- how the work is split: grid, blocks, warps, threads, and what is fused
- data movement: layouts, shared memory, registers, and the precision of intermediate values
- measured speedups, and what limits the design now
- which parts come from existing libraries, and which are our own work

The PDFs are built from `docs_src/*.html` with `python docs_src/build.py` (headless Chrome; checks one page each).
