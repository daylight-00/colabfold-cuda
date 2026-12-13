"""Check FP32 standalone CUDA output against a local Transformers snapshot."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "fixtures/bioemu2/6mrr.json").read_text())
    sequence = fixture["sequences"][0]["protein"]["sequence"]
    reference = EsmModel.from_pretrained(args.snapshot, add_pooling_layer=False,
                                         attn_implementation="eager", local_files_only=True).float().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    model = next(args.bundle.glob("esm2-*.bin.zst")).name.split(".")[0]
    with TemporaryDirectory() as tmp, torch.inference_mode():
        work = Path(tmp)
        sequences = [sequence[:15], sequence]
        (work / "seq.txt").write_text("\n".join(sequences))
        subprocess.run([root / "cf-plm", model, args.bundle.resolve(), "fp32", "seq.txt", "out"],
                       cwd=work, check=True)
        for i, seq in enumerate(sequences):
            target = reference(**tokenizer(seq, return_tensors="pt")).last_hidden_state[0, 1:-1].numpy()
            actual = np.load(work / f"out/{i}.npy")
            if actual.shape != target.shape:
                raise AssertionError(actual.shape)
            error = np.linalg.norm(actual - target) / np.linalg.norm(target)
            print(model, len(seq), "relative L2", error)
            if not error < 1e-3:
                raise AssertionError(error)


if __name__ == "__main__":
    main()
