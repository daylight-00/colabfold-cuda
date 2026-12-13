# cf-esm3

An independent executable for ESM3 Small Open. It uses the upstream PyTorch SDK
(tested with esm 3.4.3) including the structure and function codecs. The standalone
CUDA sequence embedding path remains available in [cf-plm](../plm/README.md).
Use the Python environment containing esm, PyTorch and NumPy. Supply the full
local snapshot directory containing data/weights and the tokenizer data.

```sh
./cf-esm3 encode protein.json encoded --snapshot "$SNAPSHOT"
./cf-esm3 forward encoded/tokens.npz states --snapshot "$SNAPSHOT"
./cf-esm3 decode encoded/tokens.npz decoded --snapshot "$SNAPSHOT"
python esm3/test_cli.py "$SNAPSHOT"
```

Each command writes a new directory. Input may be a PDB, a JSON object with
SDK ESMProtein fields, or the unbatched token NPZ from encode. Decode requires
the NPZ. Use one protein per invocation. Function annotations use label, start
and end. Coordinates use the SDK atom layout. The SDK resolves all model files
from the local snapshot, including the lazy decoders.

Forward exports embeddings and logits for sequence, structure, secondary
structure, SASA, function and residue annotations as NumPy arrays. It preserves
the batch dimension and special tokens. For a single uninterrupted chain,
compare embeddings[0, 1:-1] with cf-plm. Use --attentions for per-layer
attention maps when memory permits. Forward uses FP32 by default.

Generate accepts a JSON file via --config with the SDK GenerationConfig
fields. It uses the SDK inference precision and returns decoded protein.json
and, when coordinates are present, structure.pdb. The CLI defaults to --seed 1
and --device cuda. The smoke test covers encode, decode and all forward heads.
