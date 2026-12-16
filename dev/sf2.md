# SimpleFold2 CUDA validation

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

## Pose batching and fused BF16 projections

The throughput configuration adds `--fast --pose-batch=5` to `--bf16 --graph`. The optimization changes the shapes of the matrix products. The checkpoint, precision policy, sampling schedule and five noise seeds stay fixed.

- The sampler flattens pose and residue or atom dimensions for projections. Attention, centering, positional indices, pooling and Philox draws remain independent for each pose. A short final group reuses a prefix of the features and gets its own graph.
- Time and length determine the AdaLN projections. For schedules of at most 256 steps the job computes them for all times once and selects a row before each graph replay. The cache is local to the feature file.
- The gate and value weights share a BF16 matrix. LayerNorm writes packed operands for QKV and SwiGLU. The attention residual and bias feed the second normalization directly. SiLU and multiplication run in FP32 before the output is packed for the down projection.
- The optional cuBLASLt search tests up to six algorithms against the existing GEMM on each new shape with at least 32 rows. Search runs outside graph capture. The process retains the selected plans and a 16 MiB workspace. Algorithm choice can vary between runs.

### Paired 3B comparison

Seven RTX 4090 GPUs at 300 W ran the same 12 query-only complexes, 175–558 tokens. Each input stayed on the same GPU across configurations. Each process loaded the checkpoint before timing and measured each job twice consecutively, including the first use of each shape. The job timer includes feature loading, encoding, cache setup, capture, sampling and mmCIF output. It excludes PLMs, confidence and scoring. Each job generated five poses at 100 steps, seeds 42–46. Times are medians of per-input means. Speedups are medians of per-input ratios to the new run of the original BF16 graph path. The order of the original and five-pose paths varied by GPU. The tuned run followed the other measurements.

| Additions to BF16 + graph | Seconds per five poses | Speedup | CORE-5N MAE | Spearman ρ | Median ligand RMSD (Å) | Successful poses |
|---|---:|---:|---:|---:|---:|---:|
| None | 9.833 | 1.00× | 0 | 1.000 | 0 | 42/60 |
| Fast, one pose at a time | 8.881 | 1.13× | 0.0148 | 0.937 | 0.085 | 42/60 |
| Fast, five poses together | 7.651 | 1.29× | 0.0084 | 0.979 | 0.090 | 42/60 |
| Fast, five poses together, tuned | 7.942 | 1.25× | 0.0202 | 0.944 | 0.105 | 43/60 |

This table uses CORE Score 0.6.5 with OpenStructure ligand matching on the five outputs. The downstream pocket-alignment calculation is reported separately below. Score errors and rank correlations use the 12 ensembles. Ligand RMSD compares the 60 matched seeds to the original BF16 graph path in the output frame, without alignment or symmetry correction. Pose success requires PoseBusters validity, reference ligand RMSD below 2 Å and lDDT-PLI above 0.8. All four settings had at least one successful pose on nine complexes and the same three highest-scoring complexes.

With five poses together and tuning off, paired speedups ranged from 1.12× to 1.60×. The largest absolute score change was 0.0333 on 7mdp. The two repeats within each configuration reproduced every mmCIF byte for byte. None of the 60 fast five-pose outputs was identical to its original BF16 counterpart. This small panel does not establish ranking equivalence on a new screen. Even on the second run alone, the tuned median was 7.850 s versus 7.638 s without tuning.

### Regression checks

- Built for sm_75 and sm_89 and ran on sm_89. The dense attention comparison passed 48 cases across batch widths 1 and 5, both window types and 12 lengths. Maximum relative L2 error was 0.000830 or less.
- On 155M, the five-seed, eight-step FP32 reference and BF16 replay checks passed on CDK2 and ubiquitin. For these inputs and the shared duplicate-row alignment, FP32 graph batches of 2 and 5 differed from the original per-seed coordinates by at most 0.000644 Å overall RMSD. Width 2 exercised a final group of one pose.
- The duplicate-row alignment at seed 46 exceeded the strict first-velocity maximum error limit of 0.0002 against Apple SDPA (0.000284) and FlexAttention (0.000403). The previous build at `f8467517` reproduced the SDPA discrepancy. All 15 serial FP32 input traces, first velocities and final coordinate files were byte-identical across the two builds. The tolerance is unchanged.

## Apple BF16 comparison on RTX 4090

The [Apple benchmark](../sf2/bench_apple.py) uses the released 3B structure model at Apple commit [79af3612](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29) with PyTorch 2.8.0+cu128. The released predictor normally runs the structure model in FP32. This experiment adapts it to the BF16 speed protocol. The exact casts in Apple's internal benchmark are unknown.

Under BF16 autocast, the FP32 RMSNorm scale promotes Q and K while V remains BF16. The benchmark converts Q and K to V's dtype immediately before FlexAttention and passes Apple's original local block mask into the compiled trunk. It compiles the encoding trunk, both atom trunks and the flow trunk independently with static shapes and full graphs. The patch is scoped to the benchmark process.

Prepare a query-only job with `sf2/prepare.py --gate` using the same checkpoint for both implementations. Each directory then contains the unpacked Apple tensors and the packed CUDA features.

```bash
python sf2/bench_apple.py --weights-dir "$SF2" --out work/apple-batch --trace-noise "$JOB_DIR"
python sf2/bench_apple.py --weights-dir "$SF2" --out work/apple-serial --serial "$JOB_DIR"
./cf-sf2 --weights-dir="$SF2" --out=work/native --job="$JOB_DIR" --bf16 --graph --fast --pose-batch=5 --steps=100 --samples=5
```

The serial run calls the Apple sampler once per seed. The batched run expands a single encoding across five poses and supplies an independent PyTorch generator for each pose, retaining the original sampler equations. The optional noise trace records all initial and churn draws during warm-up. Each shape receives one warm-up followed by two timed runs. Use distinct job names for repeated native inputs. In the timing files, trial zero covers the first call for the shape. The Apple timer includes the first compilation in trial zero only.

On the same 12 inputs and GPU assignments as the paired 3B comparison, the compiled Apple batch took 8.19 s per five poses and native batch 5 took 7.66 s. Median paired speedup was 1.10×. The three shortest inputs (175–183 tokens) each gained at least 1.30×. At 558 tokens the Apple batch took 13.04 s and the native batch took 13.11 s. With static compilation, the first Apple call per input took a median 83.71 s including warm-up. Compiled graph counts stayed fixed across the two timed repeats for each shape.

A separate native diagnostic build recorded the initial noise and 100 churn draws at each seed using the sampler's Philox kernel. All 6,060 arrays matched the batched Apple draws exactly. The median first-velocity relative L2 error was 1.34%. Across the 60 matched seeds the median ligand RMSD was 0.396 Å in the output frame and 0.039 Å after fitting the test protein to the Apple prediction's 5 Å pocket backbone. The latter used the original heavy-atom order. The largest pocket-aligned difference was 3.05 Å on 7mdp, seed 45.

The downstream CORE-N5 implementation aligns each ensemble to the first pose's pocket, matches ligand atoms by element and averages the three nearest distances capped at 2 Å. Comparing the two batched paths gave MAE 0.0291 and Spearman ρ 0.958. Both ranked 8wdx, 7un0 and 7faj highest. The largest score change was 0.152 on 7mdp. The strict success indicator agreed for every seed, with 42 successful poses on nine complexes. Physical validity alone differed, with 57 valid Apple poses and 58 native poses.

For context, five serial Apple calls took a median 15.98 s after compilation. Native batch 5 was 2.11× faster by paired ratios. Apple serial versus native batch had CORE-N5 MAE 0.0256, Spearman ρ 0.972 and median pocket-aligned ligand RMSD 0.038 Å. Switching from serial to batched sampling within Apple alone gave MAE 0.0289, ρ 0.944 and 0.034 Å. All three modes agreed on the success classification of every pose. The three highest-ranked complexes were the same, with a different order in the serial run.

## Native input

The native path accepts standard proteins without an MSA. It reads the original Profluent-E1 600M and ESM-C 6B safetensors, including the ESM-C sharded index. The frozen PLM weights are distinct from the structure weights. The native PLMs always use BF16 projections with FP32 accumulation. The optional BF16 structure loader packs one projection at a time. The original prepared-directory interface remains available for validation and for unsupported input types.

The E1 mix includes the input embedding and ends with the last normalized output. The ESM-C mix takes each of 80 block outputs followed by the normalized final state. The embedding-first callback in the EF2 tower would shift the indices. The two learned mixtures are RMS-normalized separately. The standard residue dictionary is generated once for the whole alphabet by `python sf2/export_residues.py`. The predictor does not load this tool or use per-query Python.

### Checks on RTX 4070 Ti, 12 GiB

- The native regression ran with empty executable and Python search paths in the child process. On Apple's 76-residue ubiquitin, the 155M checkpoint with FP32 structure arithmetic, seed 42 and 200 steps gave relative L2 errors of 0.01145 for E1 and 0.00646 for ESM-C against the Apple-prepared mixtures. The atom and token indices matched. The maximum absolute difference in non-PLM input features was below 0.000001. After fitting all 601 heavy atoms, the RMSD against the same CUDA sampler with Apple-prepared inputs was 0.021 Å. This comparison isolates input preparation.
- An intervening prepared job followed by the same native sequence in FASTA gave a byte-identical mmCIF. The Apple GCN4 homodimer JSON and colon-separated FASTA gave five identical pairs of mmCIFs using BF16, CUDA Graph, fast projections and pose batch five at 100 steps. The eight-step prepared-input gate against Apple passed for two seeds with BF16 replay checks.
- The 410M, 850M and 3B checkpoints each produced a finite 601-atom mmCIF directly from the ubiquitin sequence at 100 steps in BF16. These are smoke tests. The device-resident PLM cache requires a larger GPU and has not been validated.
- **Ligands remain experimental.** A local ATP component and the Apple CDK2 SMILES example produced parseable files. See [ligand input parity](#ligand-input-parity) for the symmetry correction and input comparisons.
- The final 155M regression on one device took 10.72 s for the first native job and 1.71 s for a repeated native job, including 10.18 s and 1.21 s of input processing respectively. The complete process with an additional prepared reference job took 13.22 s before teardown. A separate run on the second GPU during concurrent testing had a 41 s repeat. These isolated observations reflect host staging and system load. They cannot establish a steady-state rate or a speedup over EF2. No confidence or external scoring was run.

For a regression check, use the 155M checkpoint and the Apple checkout described in the [user guide](../sf2/README.md). The first command prepares the reference only. The second uses NumPy and safetensors for comparison and invokes the standalone binary directly.

```bash
python sf2/prepare.py "$APPLE/examples/monomer_ubiquitin.json" --weights-dir "$SF2" \
  --esmc "$ESMC" --e1 "$E1" --out work/native-reference --msa-mode single --stream-esmc
python sf2/check_native.py --weights-dir "$SF2" --esmc "$ESMC" --e1 "$E1" \
  --example "$APPLE/examples/monomer_ubiquitin.json" --prepared work/native-reference/ubiquitin
```

### Ligand input parity

The Apple CDK2 SMILES example was run with the same 155M CUDA sampler, FP32 structure arithmetic, 200 steps and paired seeds 42–46 on an RTX 4070 Ti. The reference used Apple-prepared features. These measurements isolate input preparation and do not assess accuracy against experimental coordinates or parity with Apple's full sampler.

We fitted the 2,397 protein heavy atoms and measured the 13 ligand atoms without refitting them. The previously reported 1.170 Å for seed 42 used the first graph match, which can exchange equivalent fluorine atoms. Taking the minimum over all 12 stereochemistry-preserving mappings gives 0.448 Å for those same coordinates. All entries below use this symmetry correction.

| Input atom order | Eigensolver | Seed 42 RMSD (Å) | Median RMSD (Å), five seeds |
| --- | --- | ---: | ---: |
| Original SMILES | Jacobi | 0.448 | 1.135 |
| Apple order | Jacobi | 0.483 | 1.060 |
| Original SMILES | FP32 LAPACK | 0.533 | 1.261 |
| Apple order | FP32 LAPACK | 0.309 | 0.309 |

Replacing one group of Apple features at a time with its native Jacobi-path counterpart at matched atom order gave median RMSDs of 0.029 Å for the PLM mixtures, 0.308 Å for the ligand reference conformer and 1.040 Å for the ligand spectral features. These effects are not additive. The generalized graph Laplacian admits sign changes and rotations within repeated eigenspaces. Both alter the features seen by the sampler. At matched order, OpenBLAS 0.3.34 with LP64 `LAPACKE_ssygvd` reproduced the reference spectral features to a maximum absolute error of 2.4 × 10⁻⁷. The reference conformer still differs.

For this example, RDKit canonical isomeric SMILES reproduced the Apple order. The default SMILES parser preserves input order. The optional RDKit plugin below canonicalizes it. The following check uses RDKit, Biotite, NumPy and safetensors with the [prepared CDK2 reference](../sf2/README.md#prepared-inputs-and-reference-checks). Set `LAPACKE` to the absolute path of a trusted LP64 library. The check reports both mapping metrics and requires the matched spectral error to be below 0.0001. This single complex does not establish a general improvement for other ligands.

```bash
python sf2/check_ligand.py --weights-dir "$SF2" --esmc "$ESMC" --e1 "$E1" \
  --example "$APPLE/examples/protein_smiles_ligand.json" \
  --prepared work/inputs/cdk2_smiles_ligand --lapack "$LAPACKE"
```

### Public ligand comparisons

These are paired input-preparation checks on an RTX 4070 Ti with SF2-155M, FP32 structure arithmetic, 200 steps and no MSA. Both sides use the same CUDA sampler. The reference uses features prepared by Apple SimpleFold2 at `79af3612`. We aligned on all protein heavy atoms and measured ligand coordinates without a ligand fit. The [seed-level results](sf2-ligand.csv) give the PDB and CCD IDs for the 12 public complexes.

| Input | Pairs | Original median RMSD (Å) | Updated median RMSD (Å) | Updated maximum (Å) |
|---|---:|---:|---:|---:|
| Apple CDK2 SMILES, seeds 42–46 | 5 | 1.135 | 0.029 | 0.105 |
| 12 CCD complexes, seeds 42–44 | 36 | 0.731 | 0.040 | 0.401 |

The CDK2 check uses symmetry correction as above. With RDKit 2025.03.6 and the same LAPACK build as SciPy 1.17.0, the original and canonical SMILES produced identical ligand features. The two-stage embedding assigns stereochemistry before generating the reference conformer. The original standalone implementation used colabfold-cpp geometry and Jacobi.

On the CCD panel, both implementations preserved the same CCD atom names and order, so we compared by atom identity without symmetry remapping. The original implementation recentered ideal coordinates and used CCD stereo tags. The revised path reads unshifted ideal coordinates, assigns stereo with RDKit and uses the LP64 `scipy_LAPACKE_ssygvd` from the reference environment. The dictionary was Biotite 1.6.0. All 36 paired RMSDs decreased. The median of the 12 within-complex medians decreased from 1.270 to 0.038 Å. The maximum absolute difference in ligand conformer features was 5.96 × 10⁻⁸. Stereo labels and the spectral features matched exactly on this panel. PLM arithmetic still differs.

A library change alone can matter. A separate OpenBLAS build gave a different eigenbasis on 8OV7. Reading CCD tags without RDKit disagreed at a tertiary nitrogen on 8ASF. The results describe numerical agreement for these inputs. The 12 CCD cases do not test automatic SMILES-to-CCD resolution. Experimental pose accuracy remains a separate question.

For CDK2, add `--rdkit /absolute/path/to/sf2-rdkit.so` to the preceding check. For CCD jobs, run the native queries with `--trace` and the prepared references in separate output directories with identical job names and paired seeds. The check requires matching protein and CCD atom identities.

```bash
python sf2/check_ccd.py --native "$NATIVE_OUT" --reference "$REFERENCE_OUT" \
  --prepared "$PREPARED" --seeds 42 43 44
```

### Confidence validation

The [per-pose checks](sf2-confidence.csv) cover ubiquitin, GCN4, the CDK2 SMILES example, 8WDX and 8ASF. We used 155M at seeds 42 and 43 and 3B at seed 42, with 200 steps and single-sequence inputs. Enabling confidence preserved all 15 coordinate arrays exactly. Only the 3B predictions fall within Apple's published confidence evaluation scope.

The native scorer used BF16 trunk projection operands, FP32 attention in the confidence trunk and an FP32 head on an RTX 4070 Ti. The reference used Apple's PyTorch scorer on CPU with FP32 arithmetic and SDPA. Both scored the same final coordinates. The `head` rows hold the encoding and flow latents fixed. The `apple` rows use Apple-prepared PLM states with the confidence model's learned mixtures and independently recompute the trunk. The atom and pair columns give within-pose mean absolute errors. The TM columns give absolute differences. The table reports medians across poses. Ubiquitin has no ipTM.

| Comparison | pLDDT (0–100) | PAE (Å) | PDE (Å) | pTM | ipTM |
|---|---:|---:|---:|---:|---:|
| Fixed latents | 7.25e-6 | 5.92e-7 | 1.26e-7 | 3.11e-8 | 6.13e-8 |
| Independent PLMs and trunk | 0.0641 | 0.0256 | 0.00574 | 0.00111 | 0.00169 |

The largest absolute ipTM difference was 0.00812 on the 3B CDK2 pose. This small sample cannot establish calibration or reliable ordering of near ties. The NPZ arrays loaded in NumPy, token metadata matched Apple, PDE was symmetric and the ranking CSV referenced all poses in descending score order.

To reproduce the two checks, use the native example in the [guide](../sf2/README.md#optional-confidence) with `--trace --samples=1` and the same Apple query. Set `SF2` to a structure checkpoint and `CONFIDENCE` to the separate confidence weights. The following prepares an independent confidence mixture and compares the CPU scorer with the native outputs.

```bash
python sf2/prepare.py "$APPLE/examples/monomer_ubiquitin.json" --weights-dir "$SF2" \
  --e1 "$E1" --esmc "$ESMC" --stream-esmc --msa-mode single \
  --confidence-dir "$CONFIDENCE" --out work/score-reference
python sf2/check_confidence.py --confidence-dir "$CONFIDENCE" \
  --out work/scored --reference work/score-reference "$APPLE/examples/monomer_ubiquitin.json"
```

Without `--reference`, the trunk check uses the traced native confidence mixture. The script always checks the head separately. None of the earlier coordinate-only timings include this extra scoring pass.
