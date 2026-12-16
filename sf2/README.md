# SimpleFold2 coordinates on CUDA

`cf-sf2` generates one mmCIF per seed from a prepared job. Its default five poses use seeds 42–46 and 200 steps. The executable loads the original local FP32 structure weights once and runs the encoding trunk, atom encoder, flow transformer, atom decoder and sampler in C++/CUDA. The separate preparation tool uses Apple's chemistry, E1-600m, ESM-C 6B and learned layer mix. Only preparation and reference checks require Python.

The tested model is **SimpleFold2-155M**. Use the structures as inputs to a separate coordinate-based scorer such as CORE-N5. The port has no confidence model, PAE, ipTM or ranking. B-factors are zero. It does not run CORE.

## Local inputs

This is a research derivative. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. Review [the agreement](LICENSE_MODEL) and [changes and notices](NOTICE) before use. The model is limited to non-commercial scientific research and academic development. No weights are included or fetched by the port.

Use Python 3.12 with [Apple SimpleFold2 at 79af3612](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29) and its dependencies. Supply local directories for the following releases.

| Variable | Input |
|---|---|
| `SF2` | [Apple SimpleFold2-155M](https://huggingface.co/apple/simplefold2_155m) with original `config.yaml` and `model.safetensors`. Preparation verifies Apple's published SHA-256. |
| `E1` | [Profluent E1-600m at 52d959fb](https://huggingface.co/Profluent-Bio/E1-600m/tree/52d959fb87a609d15cf223a485127b29ed5c382a). See the [E1 license](https://github.com/Profluent-AI/E1/blob/main/LICENSE). |
| `ESMC` | [Biohub ESM-C 6B at 89c554c4](https://huggingface.co/biohub/ESMC-6B/tree/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa). See the [model card and third-party notices](https://huggingface.co/biohub/ESMC-6B/blob/89c554c46a44d825fbfbe3ce2a6bdc539770bdaa/README.md). |

## Run

From the repository root, with `APPLE` pointing to the pinned Apple source checkout and the three variables above set to local directories, run

```bash
bash build.sh sf2
python sf2/prepare.py "$APPLE/examples/protein_smiles_ligand.json" \
  --weights-dir "$SF2" --esmc "$ESMC" --e1 "$E1" --stream-esmc \
  --out work/inputs --msa-mode single --gate

./cf-sf2 --weights-dir="$SF2" --job=work/inputs/cdk2_smiles_ligand \
  --out=work/poses --seed=42 --samples=5 --steps=200
```

The first pose is `work/poses/cdk2_smiles_ligand/seed_42/cdk2_smiles_ligand_seed_42_sample_0.cif`. Each job needs a new destination. Repeat `--job=DIR` with different job names to keep the checkpoint resident across jobs.

- Preparation accepts Apple query JSON, FASTA or a directory. Use JSON for ligands. `--stream-esmc` stages one block on CUDA at a time for GPUs with limited memory. Host RAM must hold the PLMs. The reference preparation used a 12 GB GPU and 62 GiB of host RAM.
- `--msa-mode single` shares features across poses. `provided` reads local alignments and `auto` uses them when available. When an alignment is used, pass matching `--seed` and `--samples` to preparation because E1 can receive a different context at each seed. No sequence is sent to an MSA service.
- `--tf32` opts into TF32 cuBLAS multiplication with FP32 weights. See [validation notes](../dev/sf2.md) before using it. `--trace` saves the first denoiser input and velocity as raw FP32 arrays.
- Omit `--gate` for routine preparation. It retains the unpacked inputs used by the Apple reference. Test a prepared job with

```bash
python sf2/gate.py --weights-dir "$SF2" --attention flex --steps 200 --samples 5 \
  work/inputs/cdk2_smiles_ligand
```

The sampler requires unpadded inputs, contiguous atom groups, 64-channel attention heads and at most 8,192 tokens. GPU memory may impose a lower limit. Other released structure sizes have compatible code paths but have not been validated.
