# FlashGDN

[![PyPI](https://img.shields.io/pypi/v/flashgdn)](https://pypi.org/project/flashgdn/) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BranchingNLP/FlashGDN/blob/main/notebooks/flashgdn_colab.ipynb)

**Gated DeltaNet written from scratch**: first in plain C, then in CUDA, packaged as a PyTorch library.
Built for [Grace](https://huggingface.co/BranchingNLP), BranchingNLP's family of small hybrid language models,
where it runs both training and chat serving.

- **Faster than fla** on forward + backward in bf16 on Ampere: 3.0 ms vs 3.4 ms on an RTX 3070.
- Hand-written CUDA: fused chunked kernels, hand-derived backward, bf16 tensor cores via raw `mma.sync`.
- Drop-in for [fla](https://github.com/fla-org/flash-linear-attention): `flashgdn.patch_fla()`.

```bash
pip install flashgdn
```

```python
from flashgdn import gdn_chunk, gdn_recurrent

# training: chunked form, fused CUDA kernels (forward + backward)
o, state = gdn_chunk(q, k, v, beta, g, initial_state=None, output_final_state=True)
o.sum().backward()

# inference / decoding: recurrent form, state kept in registers
o, state = gdn_recurrent(q, k, v, beta, g, initial_state=state, output_final_state=True)
```

Shapes: `q, k: [B, T, H, K]` (L2-normalised), `v: [B, T, H, V]`, `beta, g: [B, T, H]`
(`beta ∈ (0, 1)`, `g ≤ 0` is the log-decay). Same convention as fla.

### Drop-in for fla

Already using fla? One line swaps its Gated DeltaNet kernels for FlashGDN's; everything else in your model
stays the same:

```python
import flashgdn
flashgdn.patch_fla()        # fla.layers.GatedDeltaNet now runs on FlashGDN kernels
# flashgdn.unpatch_fla()    # back to fla's Triton kernels
```

`flashgdn.chunk_gated_delta_rule` takes fla's exact arguments (in-kernel gate with `A_log`/`dt_bias`,
beta sigmoid, negative eigenvalues, q/k L2 norm, `state_v_first`), with or without fla installed.
Cases FlashGDN doesn't cover yet (packed sequences with `cu_seqlens`, `K > 64`, CPU tensors) fall back to fla.

## Speed

One GDN layer of Grace (batch 4 × 2048 tokens, 12 heads, K = 64, V = 128), RTX 3070:

| implementation | inputs | forward | forward + backward |
|---|---|---:|---:|
| **FlashGDN fused, `MODE="bf16"`** | bf16 | 1.1 ms | **3.0 ms** |
| fla `chunk_gated_delta_rule` (Triton) | bf16 | 1.1 ms | 3.4 ms |
| FlashGDN fused, `MODE="bf16"` | fp32 | 1.4 ms | 3.4 ms |
| FlashGDN fused, `MODE="tf32"` | bf16 | 1.8 ms | 7.2 ms |
| FlashGDN fused, `MODE="tf32"` | fp32 | 1.8 ms | 7.2 ms |
| fla `chunk_gated_delta_rule` (Triton) | fp32 | 2.2 ms | 8.5 ms |
| FlashGDN fused, `MODE="fp32"` (exact) | fp32 | 2.8 ms | 9.9 ms |
| FlashGDN chunked, PyTorch + `torch.compile` + state kernel | fp32 | 4.5 ms | 12.6 ms |
| FlashGDN recurrent | fp32 | 2.6 ms | 44.2 ms |

Tesla T4 (Colab free tier, sm_75, fp16 inputs). Turing has no bf16 tensor cores, so FlashGDN runs its exact fp32 path
and fla runs on hardware its Triton kernels aren't tuned for: read this as "usable on Turing", not as a head-to-head:

| implementation | forward | forward + backward |
|---|---:|---:|
| **FlashGDN** | 17.7 ms | **32.0 ms** |
| fla (Triton) | 30.4 ms | 74.0 ms |

End to end, training a 64M hybrid Grace model on the RTX 3070 runs at the same tokens/s with FlashGDN inside fla
as with fla's own kernels, with matching validation loss. Recurrent decoding: 8.7 µs per token per layer.

Times are `torch.autograd.grad(o, inputs, dO)` after warm-up, from `tests/test_flashgdn_chunk.py`.
Numbers from other GPUs are very welcome: run the Colab notebook or the test and open an issue.

### How it got there

Hand-derived chunked backward → fused kernels → blocked 16×16 triangular inverse →
bank-conflict-free shared memory (padded rows, warp-per-row reductions) → bf16 intermediates →
bf16 tensor cores via hand-written `mma.sync` fragments → register accumulators → bf16 operand tiles →
backward fused from 6 kernels to 3 (per-chunk gradients never leave the SM) → 16-byte vectorized tile loads →
`k` staged once in shared memory instead of re-read from global memory.

From 60.8 ms (first CUDA backward) to 3.0 ms, profiling every step with Nsight Compute.

## The gated delta rule

```
S_t = α_t S_{t-1} + β_t k_t (v_t − α_t S_{t-1}ᵀ k_t)ᵀ      α_t = e^{g_t}
o_t = scale · S_tᵀ q_t
```

The chunked form (blocks of C = 64 tokens) turns this into dense matrix products inside each block,
plus a short sequential pass of the state between blocks:

```
γ = cumsum(g)    L_ij = e^{γ_i − γ_j}    A = −(diag(β) k kᵀ) ⊙ L  (strictly lower)    T = (I − A)⁻¹
u = T diag(β) v        w = T diag(β e^γ) k
v_new = u − w S        o = (q ⊙ e^γ) S + ((q kᵀ) ⊙ L) v_new        S ← e^{γ_last} S + (k ⊙ e^{γ_last − γ})ᵀ v_new
```

## What's inside

| file | what |
|---|---|
| `reference/flashgdn.c` | recurrent and chunked forms in plain C: they match to 4.5e-8 |
| `reference/flashgdn_bwd.c` | recurrent backward in C, checked with finite differences |
| `flashgdn/flashgdn_kernel.cuh` | recurrent inference kernel (one thread per state column, state in registers) |
| `flashgdn/flashgdn_opt.cuh` | recurrent training kernels: forward with checkpoints every 64 tokens + backward |
| `flashgdn/flashgdn_chunk.cuh` | chunked form: fp32 state-passing kernel (forward/backward), `cp.async` pipelined |
| `flashgdn/flashgdn_fused.cuh` | chunked form, all intra-chunk work fused: 3 kernels forward, 3 backward in bf16 mode (6 in tf32/fp32), plus the tensor-core state pass |
| `flashgdn/chunk.py` | `gdn_chunk` + a PyTorch fallback for shapes the fused kernels don't cover |
| `flashgdn/fla_compat.py` | fla-compatible `chunk_gated_delta_rule`, `patch_fla()` / `unpatch_fla()` |
| `tests/` | correctness against a naive PyTorch reference, fla comparison, benchmarks |
| `notebooks/flashgdn_colab.ipynb` | correctness + benchmark vs fla + decoding + `patch_fla()`, one click on Colab |
| `examples/grace/` | how Grace uses it: fla patch for training, cached generation for serving |

The backward of the fused chunked form (through the triangular inverse, the decays and the state pass)
is derived by hand; every kernel's math was first checked against autograd in float64 (error ~1e-15).

## Install and test

```bash
pip install flashgdn        # or, from a clone: pip install -e .
python3 tests/test_flashgdn_chunk.py
python3 tests/test_fla_compat.py      # needs fla
python3 tests/test_flashgdn_bwd.py
python3 tests/test_flashgdn.py
```

The CUDA code is compiled on first use with `torch.utils.cpp_extension` (needs `nvcc` and `ninja`) and cached;
it is rebuilt automatically when the sources change.

Options:
- `flashgdn.chunk.MODE`: what the fused kernels multiply with.
  `"bf16"` (default) bf16 tensor cores via `mma.sync`, like fla; `"tf32"` TF32 tensor cores via `wmma`;
  `"fp32"` no tensor cores and fp32 intermediates (slower, exact to ~1e-7, for checking).
  With `"bf16"`/`"tf32"` the large intermediates (u, w, T, attn, per-chunk states) are stored in bf16;
  all accumulation inside the kernels, and the recurrent state, stay in fp32.
- Inputs `q, k, v` can be fp32, bf16 or fp16: the kernels read them directly and `o, dq, dk, dv` come back in the same dtype.
- `FLASHGDN_FUSED=0`: use the PyTorch + state-kernel path instead of the fused kernels.
- `FLASHGDN_COMPILE=0`: disable `torch.compile` on that path.

## Limits

- Fused chunked kernels: `K = 64`, `V` multiple of 32. Other shapes use the PyTorch path (`K ≤ 64`).
- No packed variable-length sequences (`cu_seqlens`) yet: through the fla API they fall back to fla.
- Recurrent kernels: `K ≤ 128` (optimised path for `V ≤ 128`).
- GPUs: compute capability 7.5+ (T4 and newer). Tensor-core modes (`bf16`, `tf32`) need 8.0+ (Ampere: A100, L4, RTX 30/40/50);
  on older GPUs the fused kernels automatically run in exact `fp32` mode. Tuned on sm_86 (RTX 3070).

## License

MIT
