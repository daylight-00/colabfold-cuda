# SimpleFold2 coordinate port

The prepared-job boundary keeps Apple's query parsing, reference conformers, atom typing, PLM layer mixing and static Fourier and rotary features together. The CUDA binary consumes the original structure safetensors. It recomputes the time and noisy-coordinate Fourier features and conditions on the previous clean estimate at each step. The encoding trunk is independent of time. Its output is shared only within one feature file.

The CUDA atom mask uses blocks of 32 queries with keys from the block start minus 48 through the block start plus 79, clipped to the structure. The FP32 attention kernel stores a row of valid scores per block. CUDA Philox follows the contiguous FP32 draw order of PyTorch 2.8 for the initial noise and each churn step. This includes draws at zero churn.

## Validation on 2026-12-16

- RTX 4070 Ti 12 GB, CUDA toolkit 13.3, PyTorch 2.8.0, Python 3.12. Built for sm_75 and sm_89, executed on sm_89.
- Apple [79af3612](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29), official SimpleFold2-155M FP32 checkpoint with SHA-256 `8b8dea934025523b885643013755d34957574bffed83957bd4b088d8bc7eb3be`.
- Prepared the upstream `protein_smiles_ligand.json` and `monomer_ubiquitin.json` examples with single-sequence E1 and ESM-C. Staging ESM-C with temporary device copies produced byte-identical feature files to moving the original blocks to CUDA and back.
- Compared the generation stage against Apple's sampler with FlexAttention and `float32_matmul_precision="highest"`. Both implementations used the same PLM features, seeds 42–46 and 200 steps. The reference consumed unpacked features and generated its own noise. The native path consumed packed features. All RMSDs use the original atom order without alignment or symmetry correction.

| Example | Tokens | Atoms | Max absolute first velocity error | Max overall RMSD (Å) | Max ligand RMSD (Å) | Native time for 5 poses (s) |
|---|---:|---:|---:|---:|---:|---:|
| CDK2 + SMILES ligand | 311 | 2,410 | 5.89e-5 | 0.000521 | 0.000382 | 6.75 |
| Ubiquitin | 76 | 601 | 1.21e-4 | 0.000368 | — | 2.48 |

Times are single local observations from a multi-job gate, including feature loading, encoding, sampling, trace and mmCIF writes. They exclude Python preparation, checkpoint loading, confidence and downstream scoring. This checks numerical agreement with the strict FP32 reference. This gate does not cover Apple's default medium matmul setting or full-pipeline speed.

A short SDPA check used two seeds and eight steps on the same two inputs plus a local two-row ubiquitin alignment with a duplicate sequence to exercise per-seed files. It tests routing and shapes only. Reordering the jobs reproduced the first pose byte for byte. A missing MSA seed was rejected before any pose was written.

## TF32 experiment

On the same CDK2 input, one separate pair of five-pose runs took 7.19 s in FP32 and 5.00 s with `--tf32`. Across seeds the unaligned TF32 versus native FP32 RMSD ranged from 0.081 to 0.195 Å overall and 0.035 to 0.147 Å for ligand atoms. Keep FP32 as the comparison baseline. This single input does not establish that TF32 preserves screening decisions.

See [the port README](../sf2/README.md) for setup. To exercise a warm repeat, prepare both examples with `--gate` and pass both directories to the gate in the same command.

```bash
python sf2/gate.py --weights-dir "$SF2" --attention flex --steps 200 --samples 5 \
  work/inputs/cdk2_smiles_ligand work/inputs/ubiquitin
```

## Mixed precision and graph replay

The [test-time scaling protocol](https://arxiv.org/html/2612.08478v2#A11) uses BF16 and compiled trunks, one depth-8 MSA draw, one encoding and five 100-step samples. The [H100 timing](https://arxiv.org/html/2612.08478v2#A14) averages five benchmark sets and includes the PLMs and confidence model. The [public PyTorch predictor](https://github.com/apple-aiml-research/ml-simplefold/blob/79af3612c0aa8972e4133085bbca23434b0bfb29/simplefold2/model/sf2.py#L87-L92) specifies FP32 denoising with medium matmul precision. Applying BF16 autocast and compiling the four trunks directly on PyTorch 2.8 failed at FlexAttention with FP32 Q/K and BF16 V on CDK2. The results below compare native modes. Exact correspondence to Apple's internal BF16 casts is unknown.

The CUDA port packs projection weights once at startup. GEMMs use BF16 operands and FP32 outputs except for the length and final velocity projections. Q/K rotations and normalization run in FP32. The tiled attention kernel casts Q/K/V and unnormalized softmax weights to BF16 for the two matrix products. It keeps online softmax statistics and accumulation in FP32. Bias, residuals, modulation, noise, coordinate updates and self-conditioning stay in FP32.

Graph replay covers the self-conditioned velocity evaluation. The first step runs eagerly. Later steps copy inputs and the flow time into stable buffers. Noise draws and Euler updates stay outside the graph. A new feature file invalidates both the encoding and the graph. With a supplied alignment, preparation draws a new context per seed unless `--shared-msa` is set.

### Numerical checks

- Built for sm_75 and sm_89. Ran the BF16 checks on sm_89. The BF16 path requires an sm_80 or newer build and GPU.
- `python sf2/check_attention.py` compares 12 lengths from 1 to 513 in global and local attention against dense FP32 softmax with BF16-rounded inputs. Maximum relative L2 error was 0.0008294 on RTX 4070 Ti.
- `python sf2/gate.py --check-bf16` with two seeds and eight steps passed the strict 155M FP32 checks on CDK2, ubiquitin and the two-row alignment using one shared MSA draw. Both BF16 modes produced identical mmCIF files with graph replay and reversed job order. The duplicate-row alignment exercises feature sharing only.
- Verified all three 3B shards against Apple's metadata. On 8wdx, the 3B first velocity at seed 42 and 100 steps had relative L2 error 1.58e-6 in FP32 and 0.0340 in mixed BF16 against the Apple CPU FP32 SDPA implementation with the same first noised coordinates. This checks one denoiser call.

### RTX 4090 coordinate timings

The panel used 12 query-only protein–ligand inputs with 175–558 tokens. Each input stayed on the same device across modes on seven RTX 4090 GPUs with a 300 W limit. Each process loaded the checkpoint and completed a warm-up. Each timed job loaded the prepared features, computed one encoding, generated five poses with noise seeds 42–46 and wrote five mmCIFs. Capture time is included. PLM inference, confidence and scoring are excluded. Seconds are medians across the per-input medians of two runs. Speedups are medians of paired time ratios against native FP32 at the same size and step count.

| Model | Steps | Native mode | Seconds for five poses | Speedup |
|---|---:|---|---:|---:|
| 155M | 100 | FP32 | 2.715 | 1.00× |
| 155M | 100 | FP32 + graph | 2.654 | 1.03× |
| 155M | 100 | TF32 | 1.955 | 1.39× |
| 155M | 100 | BF16 + FP32 attention | 1.766 | 1.56× |
| 155M | 100 | BF16 + FP32 attention + graph | 1.641 | 1.65× |
| 155M | 100 | BF16 | 1.074 | 2.53× |
| 155M | 100 | BF16 + graph | 0.933 | 2.92× |
| 155M | 200 | FP32 | 5.385 | 1.00× |
| 155M | 200 | BF16 + FP32 attention + graph | 3.239 | 1.66× |
| 155M | 200 | BF16 + graph | 1.849 | 2.93× |
| 3B | 100 | FP32 | 42.971 | 1.00× |
| 3B | 100 | BF16 + FP32 attention + graph | 15.928 | 2.51× |
| 3B | 100 | BF16 | 10.196 | 4.19× |
| 3B | 100 | BF16 + graph | 9.818 | 4.33× |

Graph replay at 100 steps reproduced all five eager mmCIFs byte for byte on every input in both models with BF16 attention. The median paired speedup from replay alone was 1.15× for 155M and 1.04× for 3B. The 3B modes ran in a fixed order, so small differences may include clock drift. Holding precision fixed isolates launch overhead. Changing arithmetic or the sampling budget can change individual poses and downstream rankings.

The 155M comparison against FP32 at 200 steps gives 5.79× for mixed BF16 and graph replay at 100 steps. That ratio combines two changes. At 100 steps alone the same optimization gives 2.92×. These numbers apply to the resident CUDA port on this panel.
