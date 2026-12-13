"""Compare batched and isolated sequence inference using a local tower bundle."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def check_esmc_batch(command, flag, sequence, work):
    root, model, bundle, precision, _ = command
    short = sequence[:15]
    # Three full buckets, an incomplete bucket and a singleton. Swap neighbours
    # while keeping the first short sequence in the same slot of each batch.
    rows = [short, sequence, short[::-1], "A", short, sequence[::-1], "G"*15, short]
    (work / "seq.txt").write_text("\n".join(rows) + "\n")
    (work / "mixed.jsonl").write_text("".join(json.dumps({"sequence": s}) + "\n" for s in rows))
    named = [root, f"--model={model}", f"--bundle={bundle}", flag, "--inputs=mixed.jsonl"]
    for key, args in [
        ("single", [*command, f"{precision}-single"]),
        ("multi", [*command, f"{precision}-multi", "--batch-size=2"]),
        ("json", [*named, "--batch-size=2", f"--out={precision}-json"]),
    ]:
        subprocess.run(args, cwd=work, check=True)
        assert len(list((work / f"{precision}-{key}").glob("*.npy"))) == len(rows)

    def load(key, i):
        return np.load(work / f"{precision}-{key}" / f"{i}.npy")

    for i in range(len(rows)):
        ref = load("single", i)
        actual = load("multi", i)
        np.testing.assert_array_equal(actual, load("json", i))
        assert actual.shape == ref.shape and actual.dtype == np.float32 and np.isfinite(actual).all()
        if i in (3, 7):
            np.testing.assert_array_equal(actual, ref)
        else:
            bound = {"fp32": 1e-4, "tf32": 0.02, "bf16": 0.05}[precision]
            assert np.linalg.norm(actual - ref) < bound * np.linalg.norm(ref)
    np.testing.assert_array_equal(load("multi", 0), load("multi", 4))
    if precision == "fp32":
        for invalid in ("0", "-1", "4x", "", "99999999999999999999"):
            for args in ([*command, "bad"], [*named, "--out=bad"]):
                p = subprocess.run([*args, f"--batch-size={invalid}"], cwd=work, capture_output=True)
                assert p.returncode != 0 and b"batch-size" in p.stderr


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
            if esmc:
                check_esmc_batch(command, flag, sequence, work)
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
