# Protein language models in CUDA

The protein language-model towers that the folding networks read, kept apart from those networks so that any model
can use one. A tower turns a protein chain's residues into per-residue states; what a model does with them is the
model's own and lives with it. The shared towers run inside
`cf-ef2` and `cf-af3`. The optional `cf-plm` binary exports residue states.

| tower | file | read by | weights |
|---|---|---|---|
| **ESM-C** 600M, 300M, 6B | `esmc.cuh` | ESMFold2 (`ef2`), through its shim `ef2/src/shim.cuh`, which mixes all 37 hidden states | LocalFold's published int3 bundles (600M, 300M); 6B as resident int8 codes |
| **ESM2** 3B | `esm2.cuh` | Chai-1 (`af3 --model=chai1`), its last state onto each protein token | af3-any-model's `lm/esm2.bin.zst`, resident int8 codes (2.7 GB, not 11) |

- `esmcTower(e, ids, seq, onState)` runs ESM-C over the rows and hands every hidden state - the embedding, each
  block's, the last after the final LayerNorm - to `onState`; attention stays within a chain (`seq`). Its weights are
  the bundle entries named `c/...`; its float32 building blocks are ef2's `ops.cuh`.
- `esm2::` runs ESM2 3B one chain at a time as `[BOS, residues, EOS]` and keeps the last state, as af3-any-model's
  `alphafold3/model/esm.py` does. Its weights are the entries named `e/...`; its kernels are af3's.

Both are held to their references through the models that read them: ESM-C stage by stage in ESMFold2's oracle
checks ([dev/ef2.md](../dev/ef2.md), "Exactness"), ESM2 within 1.0e-2 of the float32 model ([dev/af3.md](../dev/af3.md),
Chai-1).

Chai-1 stays in the AlphaFold 3 family: apart from these embeddings its network is AlphaFold 3's - a pairformer
with an MSA module and templates, the atom transformer, the diffusion sampler, the confidence head - and it runs
on af3's kernels. A language model is a part a model plugs in, not a family.

---

Development notes: [dev/plm.md](../dev/plm.md).

## ESM3 Small Open residue embeddings

Build with `bash build.sh plm`. Convert the two local checkpoints once with
PyTorch and the compression dependencies in [esm3](../esm3/README.md).
The combined FP32 bundle omits prediction heads and decoders. It includes
the structure encoder for both input modes. Sequence-only jobs skip its execution.

```sh
W="$SNAPSHOT/data/weights"
python esm3/convert.py --embeddings-only "$W/esm3_structure_encoder_v0.pth" \
    "$W/esm3_sm_open_v1.pth" esm3-bundle
./cf-plm --model=esm3-small --bundle=esm3-bundle --sequence="$SEQ" --out=sequence
./cf-plm --model=esm3-small --bundle=esm3-bundle --input=protein.json --out=structure
```

Each invocation writes `<prefix>_embeddings.npy` (default prefix `esm3`), an
FP32 array of shape [L, 1536] before the output heads' final normalization.
BOS and EOS are excluded. Inference uses the compiled executable alone.

- Supply one uppercase protein sequence or a JSON object containing `sequence`
  and optional `coordinates`. Only single chains are supported.
- Coordinates in Å must have one entry per residue, in sequence order.
  Supply the N, CA and C triples or all 37 atom positions in atom37 order.
  Use JSON null for a missing atom or residue. Omit the coordinates field
  entirely for sequence-only inference.
- CUDA computes structure tokens and geometric attention in the same process.
  C++ constructs frames and selects neighbours on the host.
- Use `python esm3/test_residue_export.py "$SNAPSHOT" esm3-bundle` in the SDK
  environment to check FP32 parity, coordinate layouts and invalid inputs.

## Standalone residue states

```sh
bash build.sh plm
python plm/convert.py "$CHECKPOINT" ./tower
./cf-plm esmc-300m ./tower fp32 sequences.txt ./outputs
```

Use a local PyTorch state dict and a new bundle directory. Conversion needs
PyTorch, NumPy and either Python 3.14's zstd or the zstandard package.
For ESM3 Small Open it also needs the esm package and CUDA to capture
sequence-only default tracks in `token_table.f32`. Keep that file with its
matching bundle. Conversion writes FP32 weights and preserves the source
checkpoint's numerical precision limits. Runtime uses CUDA without PyTorch.

| model | channels | final state |
|---|---:|---|
| esmc-300m | 960 | after final normalization |
| esmc-600m | 1152 | after final normalization |
| esm3-small | 1536 | before final normalization, default tracks only |

Supply one uppercase sequence per line, without FASTA headers or whitespace.
The result for input line 1 is `outputs/0.npy`, then `1.npy` and so on.
Use a fresh output directory. Each array has shape (residues, channels),
excludes BOS/EOS and uses FP32 storage. Select `tf32` to allow TF32 cuBLAS
operations. Compare against `fp32` before adopting it for a new workload.

Run `python plm/test_embeddings.py esmc-300m ./tower` to check both precision
modes and compare a sequence processed in isolation and after a shorter input.

### ESM2 checkpoints

Convert the Hugging Face ESM2 `model.safetensors` file using the same
`plm/convert.py` command above with the safetensors package installed.
For sharded PyTorch checkpoints, pass `pytorch_model.bin.index.json` as the
input and keep all listed .bin files alongside it. Conversion checks shard
keys against the index and memory-maps weights on the CPU.
Use the original 33-token ESM2 vocabulary. Q/K/V weights are packed in FP32.
The separate Chai-1 integration still consumes its original int8 tower.

| CLI model | channels | blocks | head width |
|---|---:|---:|---:|
| esm2-8m | 320 | 6 | 16 |
| esm2-35m | 480 | 12 | 24 |
| esm2-150m | 640 | 30 | 32 |
| esm2-650m | 1280 | 33 | 64 |
| esm2-3b | 2560 | 36 | 64 |
| esm2-15b | 5120 | 48 | 128 |

The standalone path exports the final normalized residue states. All weights
must fit on one GPU. The 8M, 35M, 150M, 650M and 3B paths were compared with Transformers
on 15 and 68 residues. 15B has kernel coverage only and needs a larger GPU for model validation.
Run `python plm/test_esm2.py SNAPSHOT BUNDLE` with a local Transformers snapshot
and the converted bundle to check FP32 relative L2 error.

See [cf-esm3](../esm3/README.md) for the multimodal CUDA backend.
The RoPE kernel test covers head widths 16, 24, 32, 64 and 128 with no
checkpoints. Build it with
`nvcc -std=c++17 -arch=native plm/test_rope.cu -lcublas -lcublasLt -o /tmp/test-rope`.
