"""Compare batched and isolated sequence inference using a local tower bundle."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def main():
    widths = {"esm2-8m": 320, "esm2-35m": 480, "esm2-150m": 640, "esm2-650m": 1280,
              "esm2-3b": 2560, "esm2-15b": 5120, "esmc-300m": 960, "esmc-600m": 1152,
              "esmc-6b": 2560, "esm3-small": 1536}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=widths)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "fixtures/bioemu2/6mrr.json").read_text())
    sequence = fixture["sequences"][0]["protein"]["sequence"]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        esmc = args.model.startswith("esmc-")
        modes = {"fp32": "--exact", "tf32": "--tf32"}
        if esmc:
            modes["bf16"] = "--fast"
        for precision, flag in modes.items():
            command = [root / "cf-plm", args.model, args.bundle.resolve(), precision, "seq.txt"]
            for name, rows in [("batch", [sequence[:15], sequence]), ("alone", [sequence])]:
                if esmc and name == "alone":
                    (work / "input.jsonl").write_text(json.dumps({"sequence": sequence}) + "\n")
                    subprocess.run([root / "cf-plm", f"--model={args.model}", f"--bundle={args.bundle.resolve()}",
                                    flag, "--inputs=input.jsonl", f"--out={precision}-alone"], cwd=work, check=True)
                else:
                    (work / "seq.txt").write_text("\n".join(rows) + "\n")
                    subprocess.run([*command, f"{precision}-{name}"], cwd=work, check=True)
                for i, row in enumerate(rows):
                    path = work / f"{precision}-{name}" / f"{i}.npy"
                    state = np.load(path)
                    if state.dtype != np.float32 or state.shape != (len(row), widths[args.model]):
                        raise AssertionError("unexpected residue layout")
                    if not np.isfinite(state).all():
                        raise AssertionError("nonfinite output")
            np.testing.assert_array_equal(np.load(work / f"{precision}-batch/1.npy"),
                                          np.load(work / f"{precision}-alone/0.npy"))


if __name__ == "__main__":
    main()
