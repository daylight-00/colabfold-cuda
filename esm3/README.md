# cf-esm3

The ESM3 Small Open CLI provides two backends. Use the native CUDA backend for
multimodal forward inference, structure encoding and decoding, and numeric
function decoding. Use the upstream esm SDK for annotation labels, generation
and reference inference. For [native residue export](../plm/README.md#esm3-small-open-residue-embeddings),
use cf-plm with a sequence or a sequence and coordinates.

## Native CUDA

Build from a recursive checkout. Conversion uses PyTorch, NumPy and zstandard
(or Python 3.14's compression.zstd). Runtime requires NumPy and the compiled
cf-plm executable. It does not load PyTorch or the esm SDK.

```sh
bash build.sh plm
python esm3/convert.py "$SNAPSHOT/data/weights/esm3_sm_open_v1.pth" forward-bundle
python esm3/convert.py --structure-encoder "$SNAPSHOT/data/weights/esm3_structure_encoder_v0.pth" encoder-bundle
python esm3/convert.py --structure-decoder "$SNAPSHOT/data/weights/esm3_structure_decoder_v0.pth" decoder-bundle
python esm3/convert.py --function-decoder "$SNAPSHOT/data/weights/esm3_function_decoder_v0.pth" function-bundle
./cf-esm3 encode protein.pdb encoded --native-bundle encoder-bundle
./cf-esm3 decode encoded/tokens.npz decoded --native-bundle decoder-bundle
./cf-esm3 forward protein.json states --native-bundle forward-bundle
./cf-esm3 forward encoded/tokens.npz multimodal --native-bundle forward-bundle
```

Supply an unused output directory. The forward bundle includes the multimodal
encoder, geometric attention, all 48 transformer blocks and six output heads.
It is distinct from the sequence-only bundle produced by plm/convert.py.
Choose one GPU with CUDA_VISIBLE_DEVICES. FP32 is the default. The optional
--precision tf32 permits reduced precision in cuBLAS for forward only.
The codecs use FP32. NumPy handles geometry, neighbour selection and file I/O.

Native encode accepts single-chain PDBs with standard residues or JSON with
atom37 coordinates. Native decode accepts unmasked structure tokens. Use the
SDK for more complex PDB inputs and human-readable annotations. For numeric
scores, run `./cf-esm3 function-logits annotated.npz scores --native-bundle function-bundle`
with an integer function array of shape [N, 8]. It writes interpro_logits.npy,
keyword_logits.npy and keyword_tfidf.npy.

- JSON accepts sequence, secondary_structure (SS8), and numeric sasa values.
  Missing SS8 positions use an underscore, missing SASA values use null.
  Supply equal track lengths without special tokens.
- For function or residue annotations, run SDK encode once.
  Reuse the unbatched tokens.npz on machines with only the native runtime.
  The adapter builds backbone frames on CPU from the N, CA and C coordinates.
  It matches the SDK CLI's mean confidence of one and binary per-residue
  coordinate presence. Packed batches and custom confidence tracks are unsupported.
- Each forward pass writes embeddings.npy and six *_logits.npy arrays for
  sequence, structure, secondary structure, SASA, function and residue annotations.
  Outputs preserve batch and special-token dimensions. For an uninterrupted
  chain, compare embeddings[0, 1:-1] with the cf-plm residue states.
- --attentions writes attentions.npy in layer, batch, head, query, key order.
  This takes 48 × 24 × tokens² float32 values and temporary disk space of the
  same size. Geometric attention is separate and does not materialize this map.

## SDK backend

Use a Python environment containing esm (tested with 3.4.3), PyTorch and NumPy.
The local snapshot must include data/weights, the lazy codecs and tokenizer data.

```sh
./cf-esm3 encode protein.pdb encoded --snapshot "$SNAPSHOT"
./cf-esm3 forward encoded/tokens.npz reference --snapshot "$SNAPSHOT"
./cf-esm3 decode encoded/tokens.npz decoded --snapshot "$SNAPSHOT" --precision fp32
```

Explicit FP32 also casts the lazily loaded structure decoder for parity tests.
Use a PDB or JSON with SDK ESMProtein fields for encode. Function annotations
use label, start and end. Coordinates use the SDK atom layout. Decode requires
token NPZ. Generate accepts --config with SDK GenerationConfig fields and uses
SDK inference precision. Output is decoded protein.json and, when coordinates
are present, structure.pdb. The CLI defaults to --seed 1 and --device cuda.

## Regression tests

```sh
python esm3/test_cli.py "$SNAPSHOT"
python esm3/test_native.py "$SNAPSHOT" forward-bundle --pdb "$SNAPSHOT/data/1utn.pdb" --encoder encoder-bundle --decoder decoder-bundle
python esm3/test_function.py "$SNAPSHOT" function-bundle
```

The second test compares the SDK and CUDA FP32 results, including attention
on the text fixture and all six heads on both fixtures. The PDB test adds
synthetic function and residue token IDs to exercise the embedding tables.
The per-array acceptance criterion is relative L2 error below 1e-4.
