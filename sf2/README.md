# SimpleFold2 coordinates on CUDA

`cf-sf2` generates one mmCIF per seed from a prepared job. Its default five poses use seeds 42–46 and 200 steps. The executable loads the original local FP32 structure weights once and runs the encoding trunk, atom encoder, flow transformer, atom decoder and sampler in C++/CUDA. The separate preparation tool uses Apple's chemistry, E1-600m, ESM-C 6B and learned layer mix. Only preparation and reference checks require Python.

The CUDA sampler has generated coordinates with the **155M, 410M, 850M and 3B** checkpoints. The [numerical checks](../dev/sf2.md) describe the specific models and modes tested against Apple. Use the structures as inputs to a separate coordinate-based scorer such as CORE-N5. The port has no confidence model, PAE, ipTM or ranking. B-factors are zero.

## Local inputs

This is a research derivative. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. Review [the agreement](LICENSE_MODEL) and [changes and notices](NOTICE) before use. The model is limited to non-commercial scientific research and academic development. No weights are included or fetched by the port.

Use Python 3.12 with [Apple SimpleFold2 at 79af3612](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29) and its dependencies. Supply local directories for the following releases.

| Variable | Input |
|---|---|
| `SF2` | A local directory from [Apple's model registry](https://github.com/apple-aiml-research/ml-simplefold/blob/79af3612c0aa8972e4133085bbca23434b0bfb29/simplefold2/model/registry.py) with the original `config.yaml` and safetensors. Include the index and all three shards for 3B. Preparation verifies the weight hashes against Apple's release metadata. |
| `E1` | [Profluent E1-600m at 52d959fb](https://huggingface.co/Profluent-Bio/E1-600m/tree/52d959fb87a609d15cf223a485127b29ed5c382a). See the [E1 license](https://github.com/Profluent-AI/E1/blob/main/LICENSE). |
| `ESMC` | [Biohub ESM-C 6B at 89c554c4](https://huggingface.co/biohub/ESMC-6B/tree/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa). See the [model card and third-party notices](https://huggingface.co/biohub/ESMC-6B/blob/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa/README.md). |

## Run

From the repository root, with `APPLE` pointing to the pinned Apple source checkout and the three variables above set to local directories, run

```bash
git submodule update --init cpp
bash build.sh sf2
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

The sampler requires unpadded inputs, contiguous atom groups, 64-channel attention heads and at most 8,192 tokens. GPU memory may impose a lower limit. The 3B checkpoint requires room for all original FP32 weights during loading, including in BF16 mode.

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
- The [timing study](https://arxiv.org/html/2612.08478v2#A14) includes PLMs and confidence on H100 and uses compiled PyTorch trunks. This executable times coordinate generation from prepared features. See the [benchmark and numerical checks](../dev/sf2.md) for the scope of the comparison.
