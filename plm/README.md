# Protein language models in CUDA

The ESM-C and ESM2 towers run inside `cf-ef2` and `cf-af3` respectively, or on their own with `cf-plm`.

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

## Standalone residue states

Build with `bash build.sh plm` and pass one protein chain in uppercase (standard residues or X).

```sh
./cf-plm --model=esmc-600m --sequence="$SEQ" --out=example
```

Use `esmc-300m` (960 channels), `esmc-600m` (1152), `esmc-6b` (2560) or `esm2-3b` (2560).
The file `example_embeddings.npy` contains one FP32 row per residue after final LayerNorm, excluding BOS and EOS.
Weights are fetched into `~/.cache/localfold` or `--weights-dir=DIR`, or loaded directly with `--bundle=DIR`.
ESM-C supports `--fast` (default), `--no-fp8` and `--exact`.
ESM2 uses Chai-1's resident int8 weights in all modes.

## During folding

Add `--save-plm-embeddings` to a single local Chai-1 or ESMFold2 job on one GPU with the tower enabled.
The file `<prefix>_plm_embeddings.npy` contains final states in protein chain order before token mapping or layer mixing.
For multiple chains, `<prefix>_plm_offsets.npy` stores cumulative residue counts from zero through the total as FP32.
With `cf-ef2` also built, run `python plm/gate.py esmc-600m` to compare standalone and folding outputs for that model.

## ESM3 Small Open

Save [esm3.bin.zst](https://huggingface.co/daylight-00/af3-any-model#installation) in `~/.cache/localfold/af3am-esm3/` or `<weights-dir>/af3am-esm3/`.
Before replacing weights, move the entire old directory aside to avoid reusing its decompression cache.
Use `--bundle=DIR` for a separate directory containing the optional `esm3.int8.bin.zst`, or [export either file](../dev/tools/export_esm3.py) from the original checkpoints.
The default `--fast` uses BF16 backbone projections with FP32 accumulation when supported and memory permits, otherwise FP32.
Structure tokenization stays in FP32. Use `--exact` with the standard weights for FP32 reference results.

```sh
./cf-plm --model=esm3-small --sequence="$SEQ" --out=seq
./cf-plm --model=esm3-small --input=protein.json --out=structure
```

For structure input, supply one uppercase `sequence` and matching `coordinates` in Å, with N, CA and C or all 37 atoms in atom37 order per residue.
Use `null` for missing atoms or residues.
Both commands write `<prefix>_embeddings.npy` with 1536 FP32 values per residue before final normalization, excluding special tokens.

---

Development notes: [dev/plm.md](../dev/plm.md).
