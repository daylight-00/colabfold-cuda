# SimpleFold2 coordinate port

The prepared-job boundary keeps Apple's query parsing, reference conformers, atom typing, PLM layer mixing and static Fourier and rotary features together. The CUDA binary consumes the original structure safetensors. It recomputes the time and noisy-coordinate Fourier features and conditions on the previous clean estimate at each step. The encoding trunk is independent of time. Its output is shared only within one feature file.

The CUDA atom mask uses blocks of 32 queries with keys from the block start minus 48 through the block start plus 79, clipped to the structure. The attention kernel stores a row of valid scores per block. CUDA Philox follows the contiguous FP32 draw order of PyTorch 2.8 for the initial noise and each churn step. This includes draws at zero churn.

## Validation on 2026-12-16

- RTX 4070 Ti 12 GB, CUDA toolkit 13.3, PyTorch 2.8.0, Python 3.12. Built for sm_75 and sm_89, executed on sm_89.
- Apple [79af3612](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29), official SimpleFold2-155M FP32 checkpoint with SHA-256 `8b8dea934025523b885643013755d34957574bffed83957bd4b088d8bc7eb3be`.
- Prepared the upstream `protein_smiles_ligand.json` and `monomer_ubiquitin.json` examples with single-sequence E1 and ESM-C. Staging ESM-C with temporary device copies produced byte-identical feature files to moving the original blocks to CUDA and back.
- Compared the generation stage against Apple's sampler with FlexAttention and `float32_matmul_precision="highest"`. Both implementations used the same PLM features, seeds 42–46 and 200 steps. The reference consumed unpacked features and generated its own noise. The native path consumed packed features. All RMSDs use the original atom order without alignment or symmetry correction.

| Example | Tokens | Atoms | Max absolute first velocity error | Max overall RMSD (Å) | Max ligand RMSD (Å) | Native time for 5 poses (s) |
|---|---:|---:|---:|---:|---:|---:|
| CDK2 + SMILES ligand | 311 | 2,410 | 5.89e-5 | 0.000521 | 0.000382 | 6.75 |
| Ubiquitin | 76 | 601 | 1.21e-4 | 0.000368 | — | 2.48 |

Times are single local observations from a multi-job gate, including feature loading, encoding, sampling, trace and mmCIF writes. They exclude Python preparation, checkpoint loading, confidence and downstream scoring. This checks numerical agreement with the strict FP32 reference. Apple's default medium matmul setting, full-pipeline speedup, larger checkpoints and CORE-N5 ranking remain unverified.

A short SDPA check used two seeds and eight steps on the same two inputs plus a local two-row ubiquitin alignment with a duplicate sequence to exercise per-seed files. It tests routing and shapes only. Reordering the jobs reproduced the first pose byte for byte. A missing MSA seed was rejected before any pose was written.

## TF32 experiment

On the same CDK2 input, one separate pair of five-pose runs took 7.19 s in FP32 and 5.00 s with `--tf32`. Across seeds the unaligned TF32 versus native FP32 RMSD ranged from 0.081 to 0.195 Å overall and 0.035 to 0.147 Å for ligand atoms. Keep FP32 as the comparison baseline. This single input does not establish that TF32 preserves screening decisions.

See [the port README](../sf2/README.md) for setup. To exercise a warm repeat, prepare both examples with `--gate` and pass both directories to the gate in the same command.

```bash
python sf2/gate.py --weights-dir "$SF2" --attention flex --steps 200 --samples 5 \
  work/inputs/cdk2_smiles_ligand work/inputs/ubiquitin
```
