"""Compare all three numeric outputs of the function decoder on synthetic tokens."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from esm import pretrained
from esm.utils.constants import esm3 as constants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    ids = np.random.default_rng(42).integers(4, 260, size=(13, 8))
    ids[0, :] = 0
    ids[1, 3] = 2
    constants.data_root = pretrained.data_root = lambda _: args.snapshot.resolve()
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp, torch.inference_mode():
        tmp = Path(tmp)
        np.savez(tmp / "input.npz", function=ids)
        subprocess.run([sys.executable, root / "cf-esm3", "function-logits", tmp / "input.npz",
                        tmp / "out", "--native-bundle", args.bundle], check=True)
        model = pretrained.ESM3_function_decoder_v0("cpu").float().cuda().eval()
        for name, ref in model(torch.from_numpy(ids).cuda()).items():
            actual = np.load(tmp / "out" / (name + ".npy"))
            target = ref.cpu().numpy()
            error = np.linalg.norm(actual - target) / np.linalg.norm(target)
            print(name, "relative L2", error)
            if actual.shape != target.shape or not error < 1e-4:
                raise AssertionError(name)


if __name__ == "__main__":
    main()
