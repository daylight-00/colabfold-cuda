# SimpleFold2 on CUDA

**Profluent-E1** and **ESM-C 6B** run inside `cf-sf2` from local safetensors. A standard protein sequence goes directly to mmCIF in one C++/CUDA process, with no Python, PyTorch, MSA search or network access. The default generates five poses at seeds 42–46, with 200 steps per pose.

The CUDA sampler has generated coordinates with the **155M, 410M, 850M and 3B** checkpoints. The [numerical checks](../dev/sf2.md) describe the specific models and modes tested against Apple. Native jobs can also score each pose using [Apple's separate confidence model](https://github.com/apple-aiml-research/ml-simplefold#confidence-scores). Apple evaluated confidence on 3B predictions only.

## Local inputs

This is a research derivative. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. Review [the agreement](LICENSE_MODEL) and [changes and notices](NOTICE) before use. The model is limited to non-commercial scientific research and academic development. No weights are included or fetched by the port.

Use a CUDA toolkit with cuBLAS and a GPU with compute capability 8.0 or newer for native input. Supply local directories for these releases. The native loader checks tensor shapes and bounds. Verify the release hashes separately.

| Variable | Input |
|---|---|
| `SF2` | A local directory from [Apple's model registry](https://github.com/apple-aiml-research/ml-simplefold/blob/79af3612c0aa8972e4133085bbca23434b0bfb29/simplefold2/model/registry.py) with the original `config.yaml` and safetensors. Include the index and all three shards for 3B. The optional Python reference tool checks the release hashes. |
| `E1` | [Profluent E1-600m at 52d959fb](https://huggingface.co/Profluent-Bio/E1-600m/tree/52d959fb87a609d15cf223a485127b29ed5c382a). See the [license](LICENSE.e1), [notice](NOTICE.e1) and [attribution guidelines](https://github.com/Profluent-AI/E1/blob/main/ATTRIBUTION). |
| `ESMC` | [Biohub ESM-C 6B at 89c554c4](https://huggingface.co/biohub/ESMC-6B/tree/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa). See the [model card and third-party notices](https://huggingface.co/biohub/ESMC-6B/blob/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa/README.md). |

## Native single-sequence inference

Set `SF2`, `E1` and `ESMC` to the directories above. The example uses ubiquitin.

```bash
git submodule update --init cpp
bash build.sh sf2
./cf-sf2 --weights-dir="$SF2" --e1="$E1" --esmc="$ESMC" \
  --sequence=MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG \
  --out=work/poses-native --seed=42 --samples=1
```

The first file is `work/poses-native/sequence/seed_42/sequence_seed_42_sample_0.cif`. Use a fresh output directory or new job names. Multiple `--job=FILE` arguments share the process and weights. Each job has its own coordinates and sampling state.

- Use `:` between protein chains. Plain FASTA files use one chain per record and accept colon-separated chains. A file represents one complex. Native proteins accept the 20 standard amino acids. Typed Apple FASTA, modifications, explicit MSAs, covalent links and nucleic acids require the reference path.
- An Apple query JSON file may contain one named query with protein chains followed by optional ligand chains. Use `chain_ids` and `sequence` for proteins. For each ligand, give one chain ID and either `smiles` or one `ccd_codes` identifier with a local `--ccd-dir=DIR` containing `CODE.cif`. Repeated CCD codes are unsupported.
- Native ligands remain experimental. For CCD components supply local ideal coordinates. For SMILES the default uses colabfold-cpp. See [ligand compatibility](#ligand-compatibility) for optional native RDKit and LAPACK support.
- The structure model defaults to FP32. Its optional `--bf16` mode packs projections as weights load. Native PLM projections always use BF16 inputs and FP32 accumulation, including with the FP32 structure model. The native path reads the original PLM shards, independently of the INT8 packs used by `cf-ef2`.
- `--plm-cache=host` retains about 13 GiB of projection weights in host memory between jobs. `none` rereads projections for each distinct chain, and `device` keeps them on the GPU in addition to the structure model and activations. The device option requires substantially more than 12 GiB of VRAM. Caches contain weights only. Identical chains within one complex share the same sequence features.
- `input_seconds` includes native parsing, chemistry, both PLMs and feature packing. `seconds` includes that time, folding and mmCIF output. `process_seconds` includes startup and shared loading from entry to the end of the last job. Use an external wall timer for teardown. External scoring is excluded. Prepared directories report zero native preparation time and require separate accounting for preprocessing.

## Ligand compatibility

For a known CCD component, use the same dictionary version and explicit `ccd_codes` as the Apple reference. SF2 preserves the heavy-atom order and ideal coordinates in the supplied component file. Use `--ligand-rdkit` to assign stereo labels from the 3D component. For a non-CCD SMILES, this plugin parses canonical isomeric SMILES, checks specified stereocentres and generates a seeded reference conformer. It does not search the CCD. Apple can resolve a SMILES to a CCD code, so confirm which input Apple used before comparing.

Both options load native libraries by absolute path. Use only trusted local libraries. The plugin build below uses a prefix with RDKit 2025.03.6 development headers, Boost and Eigen. `LAPACKE` is an LP64 library exporting `LAPACKE_ssygvd` or `scipy_LAPACKE_ssygvd`. For numerical comparisons use the same build as the reference. Neither plugin needs a Python interpreter at inference time.

```bash
bash sf2/build_rdkit.sh "$RDKIT_PREFIX" "$PWD/sf2-rdkit.so"
./cf-sf2 --weights-dir="$SF2" --e1="$E1" --esmc="$ESMC" \
  --ligand-rdkit="$PWD/sf2-rdkit.so" --ligand-lapack="$LAPACKE" \
  --job="$APPLE/examples/protein_smiles_ligand.json" --out=work/ligand-native
```

Jacobi remains the default eigensolver. A different atom order or LAPACK build can change the graph eigenvectors. The [public examples](../dev/sf2.md#public-ligand-comparisons) quantify these effects. Use prepared features if the ligand cannot be represented by the native path.

## Optional confidence

Set `CONFIDENCE` to the original [Apple SimpleFold2-Confidence directory](https://huggingface.co/apple/simplefold2_confidence) with export metadata, shard index, three live trunk shards and `confidence.safetensors`. Keep the structure checkpoint in `SF2`. The following example runs with BF16 projection operands and an FP32 confidence head.

```bash
./cf-sf2 --weights-dir="$SF2" --e1="$E1" --esmc="$ESMC" --bf16 \
  --confidence-dir="$CONFIDENCE" --write-pae \
  --job="$APPLE/examples/monomer_ubiquitin.json" --out=work/scored
```

- Per seed, the mmCIF B-factor column contains per-atom pLDDT. `*_confidences.json` includes pTM, ipTM where defined, chain scores, ligand ipTM for eligible ligands, interface summaries and ranking terms. `ranking_scores.csv` sorts poses within a query. An unscored run writes zero B-factors.
- `--write-pae` adds `*_pae.npz` with `pae`, `pde`, `token_chain_ids` and `token_res_ids`. Arrays use uncompressed ZIP storage. No ipSAE2 score is computed.
- Scoring requires native inputs. Prepared jobs contain only the structure model's PLM mixture. The executable accumulates both learned mixtures in a single pass, holds confidence mixtures and sampled coordinates in host memory across jobs, then releases structure weights before loading the confidence model. Long inputs also need quadratic memory for the pair representation.
- `--bf16` packs the confidence trunk projections. Otherwise that trunk uses FP32. The head uses FP32 in both modes. The tested 12 GiB configuration uses `--bf16` with host PLM caching. `confidence_seconds` includes confidence checkpoint loading and output. `process_seconds` includes both phases. Per-query `seconds` ends before the separate scoring phase.

## Prepared inputs and reference checks

The compatibility path uses Python 3.12 with [Apple SimpleFold2 at 79af3612](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29) and its dependencies. Set `APPLE` to the source checkout.

```bash
python sf2/prepare.py "$APPLE/examples/protein_smiles_ligand.json" \
  --weights-dir "$SF2" --esmc "$ESMC" --e1 "$E1" --stream-esmc \
  --out work/inputs --msa-mode single --gate

./cf-sf2 --weights-dir="$SF2" --job=work/inputs/cdk2_smiles_ligand \
  --out=work/poses --seed=42 --samples=5 --steps=200
```

The first pose is `work/poses/cdk2_smiles_ligand/seed_42/cdk2_smiles_ligand_seed_42_sample_0.cif`. Each job needs a new destination. Repeat `--job=DIR` with different job names to keep the checkpoint resident across jobs.

- Preparation accepts Apple query JSON, FASTA or a directory. Use JSON for ligands. `--stream-esmc` stages one block on CUDA at a time for GPUs with limited memory. Host RAM must hold the PLMs. The reference preparation used a 12 GB GPU and 62 GiB of host RAM.
- `--msa-mode single` shares features across poses. `provided` reads local alignments and `auto` uses them when available. By default each pose with an alignment receives its own E1 context. Match `--seed` and `--samples` between preparation and generation. No sequence is sent to an MSA service.
- `--tf32` opts into TF32 cuBLAS multiplication with FP32 weights. See [validation notes](../dev/sf2.md) before using it. `--trace` saves the first denoiser input and velocity as raw FP32 arrays.
- Omit `--gate` for routine preparation. It retains the unpacked inputs used by the Apple reference. Test a prepared job with

```bash
python sf2/gate.py --weights-dir "$SF2" --attention flex --steps 200 --samples 5 \
  work/inputs/cdk2_smiles_ligand
```

The sampler requires unpadded inputs, contiguous atom groups, 64-channel attention heads and at most 8,192 tokens. GPU memory may impose a lower limit. For 3B on a 12 GiB card, use BF16 with the host cache. Available memory and input size determine whether a job fits.

## Check the five-pose path

Reuse the single-sequence example prepared above with `--gate`. This short test compares FP32 to Apple over eight steps and checks BF16 graph replay against eager execution in the same mode. The second command runs the 100-step throughput configuration. Use a fresh output directory for each run.

```bash
python sf2/gate.py --weights-dir "$SF2" --attention flex --steps 8 --samples 5 \
  --check-bf16 work/inputs/cdk2_smiles_ligand
./cf-sf2 --weights-dir="$SF2" --job=work/inputs/cdk2_smiles_ligand \
  --out=work/poses-100 --seed=42 --samples=5 --steps=100 \
  --bf16 --graph --fast --pose-batch=5
```

Read the five `sample_0.cif` files in numeric seed order. The Apple example assigns chain `L` to the ligand. Use the chain IDs in each query when interpreting other jobs. Compare the atom identifiers and order across poses before scoring them.

## Five poses from one MSA context

With a local alignment, the following commands follow the sampling budget in [SimpleFold2 Appendix 11](https://arxiv.org/html/2612.08478v2#A11). Prepare each checkpoint separately because the learned PLM mix depends on the checkpoint.

```bash
python sf2/prepare.py "$QUERY" --weights-dir "$SF2" --esmc "$ESMC" --e1 "$E1" \
  --stream-esmc --msa-mode provided --shared-msa --seed 42 --out work/shared
./cf-sf2 --weights-dir="$SF2" --job="work/shared/$JOB" --out=work/fast \
  --seed=42 --samples=5 --steps=100 --bf16 --graph
```

`QUERY` points to an Apple input JSON and `JOB` is the query name. Preparation samples one MSA context at seed 42 using the checkpoint depth setting of 8. The sampler reuses its encoding for five noise streams numbered 42–46. With no alignment, use `--msa-mode single` and omit `--shared-msa`.

- `--bf16` requires an sm_80 or newer GPU and build. It uses BF16 operands in the main projections and attention, with FP32 accumulation, normalization, residuals and sampling. `--fp32-attention` keeps both attention products in FP32. The checkpoint on disk stays unchanged.
- `--fast` requires `--bf16`. It precomputes shared time and length conditioning for schedules of up to 256 steps, combines the SwiGLU projections and packs activations directly into BF16. Longer schedules compute conditioning at each step.
- `--pose-batch=N` processes up to five poses from one feature file together. The default is 1. Use `--bf16 --graph --fast --pose-batch=5` for the five-pose throughput setting. Reduce the batch width to save memory. Per-seed MSA features and `--trace` require width 1.
- `--tune` optionally times cuBLASLt algorithms for BF16 projections the first time each matrix shape is used. Timings can select different algorithms across processes. Keep this off for reproducible runs. Changes to batch width or fused operations can also change coordinates.
- `--graph` captures the self-conditioned velocity computation once per feature file and batch width. It can also be used with FP32 or TF32. Capture time is included in the job timer.
- The [timing study](https://arxiv.org/html/2612.08478v2#A14) includes PLMs and confidence on H100 and uses compiled PyTorch trunks. Historical prepared-job measurements cover coordinate generation only. Native job timings include both PLMs. See the [benchmark and numerical checks](../dev/sf2.md) for the scope of the comparison.
