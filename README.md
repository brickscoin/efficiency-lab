## Measured vs modeled
| Part | Status |
|---|---|
| CUDA matmul kernels, FP16 vs FP32 matmul, LLM precision and batching | Measured on a Colab T4 (single runs, 15-30% noise) |
| Systolic array in Verilog | Simulated (functional checks pass), not built in hardware |
| Yosys cell counts | Synthesized to generic gates, not real chip area |
| Energy and precision tables | Model with approximate constants, not a measurement |
| INT4 accuracy | Not measured yet |
Learning GPU efficiency from scratch on a free Colab T4 (70 W).
Goal: understand what limits tokens per joule, as groundwork for building an efficient AI inference stack.

All numbers are from single runs on one T4. Run-to-run variation is about 15-30%, so trust big ratios, not small gaps.

## 1. Matrix multiply (N=2048, FP32, Numba CUDA)
| Kernel | GFLOPS |
|---|---|
| Naive | 98 |
| Shared-memory tiled | 144 |
| Coalesced access | 387 |
| Register tiled (4 outputs/thread) | 634 |
| PyTorch / cuBLAS | 2,826 |

Lesson: same GPU, 29x gap from memory access patterns and tuning alone.

## 2. Precision (PyTorch matmul, N=4096, T4 at 70 W)
| Precision | GFLOPS | GFLOPS/W |
|---|---|---|
| FP32 | 3,960 | 57 |
| FP16 (Tensor Cores) | 21,802 | 313 |

## 3. LLM inference (Qwen2.5-1.5B, batch 1)
| Format | tok/s | W | tok/J | Weights |
|---|---|---|---|---|
| FP16 | 25.8 | 60 | 0.43 | 3.09 GB |
| INT8 (bitsandbytes) | 6.0 | 34 | 0.18 | 1.79 GB |
| INT4 (bitsandbytes) | 18.8 | 39 | 0.48 | 1.22 GB |

Lesson: smaller weights did not give speed. The kernels matter as much as the format.

## 4. Batching (FP16)
| Batch | tok/s | W | tok/J |
|---|---|---|---|
| 1 | 29 | 60 | 0.48 |
| 8 | 237 | 63 | 3.73 |
| 32 | 760 | 65 | 11.77 |
| 64 | 1,090 | 56 | 19.59 |
| 128 | 2,499 | 68 | 36.93 |
| 256 | 3,648 | 68 | 53.70 |
| 512 | 3,906 | 67 | 58.04 |

(An earlier batch-64 run gave 1,618 tok/s and 23.9 tok/J.)
Lesson: keeping the chip busy gave about 120x better tokens/joule. Scaling flattens near the 70 W power limit.

## Caveats
- Short prompts (~80 tokens). Long contexts will stress memory capacity differently.
- Power is sampled via nvidia-smi, GPU only.
- Not comparable to datacenter numbers (different model, precision, system).

## Next
Systolic array simulation to measure data movement vs compute energy.
## 5. Data movement vs compute (energy model, not a measurement)
A systolic array was simulated in Python to check the dataflow is correct (8x8, matches numpy). Energy is then estimated with a simple formula, so this is a model, not a measurement. Per-operation energies are approximate figures from memory of published 45 nm-era estimates and will differ on modern nodes. Trust the ratios, not the absolute values.

Setup: 1024x1024 INT8 matmul, 128x128 array.

| Design | Energy |
|---|---|
| Every MAC reads from DRAM | 343.8 mJ |
| Every MAC reads from SRAM | 27.1 mJ |
| Systolic array | 1.07 mJ |

Compute alone is 0.25 mJ, so data movement is about 77% of the systolic design's energy. About half of the total is just loading the three matrices from DRAM once.

Caveats:
- The DRAM-per-MAC case is a strawman. The fairer comparison is SRAM-only (about 27x).
- The model assumes ideal reuse and ignores leakage, control logic and bandwidth limits.

Lesson: moving data costs far more than computing on it, so reuse and on-chip memory matter most.
## 6. Verilog systolic array and synthesis
A parameterized NxN INT8 systolic array in Verilog (iverilog), checked against a reference matmul in a testbench: N=2, 4, 8 all pass. Synthesized with Yosys to generic gates:

| Array | Cells | Flip-flops | Cells per PE |
|---|---|---|---|
| 2x2 | 2,316 | 96 | 579 |
| 4x4 | 9,322 | 448 | 583 |
| 8x8 | 37,449 | 1,920 | 585 |

Cell count grows with N squared, since each PE is a fixed size. Flip-flops are about 5% of cells, the rest is combinational logic.

Caveats: this is a generic-gate count, not chip area (no process library, no timing, no SRAM or control). Simulation checks function only.
## 7. Precision in hardware (Yosys, N=4 systolic array)
The same parameterized array was synthesized with different operand and accumulator widths (generic gates). Simulation passes for 16, 8 and 4-bit operands.

| Config | Cells | Flip-flops | vs INT8 acc16 |
|---|---|---|---|
| INT16, acc32 | 34,143 | 896 | 3.66x |
| INT8, acc16 | 9,322 | 448 | 1.00x |
| INT8, acc32 | 11,315 | 704 | 1.21x |
| INT4, acc8 | 2,443 | 224 | 0.26x |
| INT4, acc16 | 3,358 | 352 | 0.36x |

INT4 shrinks the MAC array by roughly 3-4x, but the wider accumulator it needs gives some of that back (+37% from acc8 to acc16).

Caveats: generic cell count, not area or power. The INT8 acc16 baseline can overflow in the worst case (a fairer baseline is INT8 acc32, about 3.4x larger than INT4 acc16). INT4 acc8 can also overflow in the worst case; the testbench values are small and do not expose it.
## 8. Precision vs energy (model, not a measurement)
The Day 8 energy model was extended with operand width. MAC energy is scaled by the Yosys cell ratio from section 7, and bytes moved scale with the operand size. 1024x1024 matmul, 128x128 array.

| DRAM energy | INT16 | INT8 | INT4 |
|---|---|---|---|
| 160 pJ/byte | 2.39 mJ (69% movement) | 1.07 mJ (77%) | 0.48 mJ (85%) |
| 40 pJ/byte | 1.63 mJ (54%) | 0.69 mJ (64%) | 0.29 mJ (75%) |

INT4 makes the MAC array about 3.4x smaller than INT8, but total energy only falls about 2.2x, because data movement dominates and only halves. Movement's share of energy grows as precision drops.

Caveats: MAC energy scaled by cell count is a crude proxy (ignores switching activity). Assumes perfectly packed 4-bit data and the same width for outputs. Accuracy loss from INT4 is not measured, so the saving is not free. Per-operation energies are approximate literature-style figures, trust ratios, not absolute values.
## 9. Accuracy of INT8 and INT4 (perplexity)
Qwen2.5-1.5B-Instruct on the first 40,960 tokens of the wikitext-2 test set, 512-token context, bitsandbytes on a Colab T4. Lower is better.

| Format | Perplexity | vs FP16 |
|---|---|---|
| FP16 | 12.63 | - |
| INT8 | 12.73 | +0.8% |
| INT4 (NF4) | 13.78 | +9.1% |

INT8 is nearly free in this test. INT4 costs about 9% in perplexity, so the energy saving in section 8 is not free.

Caveats: perplexity is a rough proxy and says nothing about chat, reasoning or coding quality. One small model, one dataset, short context. NF4 is a smarter 4-bit format than the plain integer INT4 in the Verilog design, so plain INT4 would likely be worse. Larger models usually lose less when quantized.
