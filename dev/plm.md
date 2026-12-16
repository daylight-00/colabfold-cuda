# Protein language models: development notes

## Moved from the README (2026-11-30)

From the paragraph on how the towers are checked (the README keeps its first sentence):

Moving them here changed no fold: Chai-1 and ESMFold2 are byte-identical across the move.

The README's original reference to ESM-C's oracle checks read "(ef2/README.md, "Exactness")"; that section now lives
in dev/ef2.md, and the README links there.

## Matching folding inference

Standalone ESM-C uses ESMFold2's compiler flags and fused dual LayerNorm to preserve rounding.
ESM2 uses explicit CUDA intrinsics for division and softmax exponentials to match Chai-1's `--use_fast_math`.
Compare both paths on the same GPU with the same input, weights and precision.
Use `--no-fp8` if only one path has enough memory for the FP8 weights.

## ESM3 Small Open parity

Build `cf-plm` and set `SNAPSHOT` to the local ESM3 Small Open snapshot containing `data/weights/` and `data/1utn.pdb`.
Generate FP32 references with the ESM SDK (`esm==3.4.3`) on CUDA, then test each installed bundle separately.

```sh
python plm/test_esm3.py refs --snapshot "$SNAPSHOT"
python plm/test_esm3.py refs --bundle "$HOME/.cache/localfold/af3am-esm3" --require-bf16
python plm/test_esm3.py refs --bundle "$HOME/.cache/localfold/af3am-esm3-int8" --int8 --require-bf16
```

Five 1UTN fixtures cover sequence alone, full coordinates, a 10-residue chain, a 32-residue chain with 24 missing frames and an extended chain with a missing frame.
Relative L2 limits are 1e-4 for standard exact, 0.005 for standard fast and 0.02 for both INT8 modes.
Omit `--require-bf16` to allow FP32 fallback, which must match exact output for the same bundle.
