"""Check sequential ESM-C CUDA Graph replay, invalidation and eager parity."""
import argparse
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory


def check(exe, model, bundle, precision, work):
    rng = random.Random(42)

    def sequence(n):
        return "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=n))

    # A growing input must invalidate all captured scratch pointers.
    rows = [sequence(15) for _ in range(192)] + [sequence(223)]
    rows += [sequence(15) for _ in range(66)] + [rows[0], sequence(8)]
    (work / "seq.txt").write_text("\n".join(rows) + "\n")
    (work / "seq.jsonl").write_text("".join(json.dumps({"sequence": s}) + "\n" for s in rows))
    flag = {"fp32": "--exact", "tf32": "--tf32", "bf16": "--fast"}[precision]
    pos = [exe, model, bundle, precision, "seq.txt"]
    named = [exe, "--model=" + model, "--bundle=" + str(bundle), flag, "--inputs=seq.jsonl"]
    intervals = []
    for label in ("eager", "replay"):
        out = precision + "-" + label
        if (precision == "bf16") == (label == "eager"):
            cmd = [*named, "--out=" + out]
        else:
            cmd = [*pos, out]
        if label == "eager":
            cmd.append("--no-graph")
        result = subprocess.run(cmd, cwd=work, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        assert result.stderr.count("replaying ESM-C CUDA graph for 15 residues") == (2 if label == "replay" else 0)
        files = [work / out / f"{i}.npy" for i in range(len(rows))]
        # Use the time between output files as a local filesystem throughput estimate.
        intervals.append((files[191].stat().st_mtime_ns - files[63].stat().st_mtime_ns) / 128e6)
        if label == "eager":
            reference = files
        else:
            for before, after in zip(reference, files):
                assert before.read_bytes() == after.read_bytes(), after.name
            assert files[0].read_bytes() == files[-2].read_bytes()
    print(model, precision, len(rows), *intervals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["esmc-300m", "esmc-600m", "esmc-6b"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--precision", choices=["fp32", "tf32", "bf16"])
    args = parser.parse_args()
    exe = Path(__file__).resolve().parents[1] / "cf-plm"
    for mode in [args.precision] if args.precision else ["fp32", "bf16", "tf32"]:
        with TemporaryDirectory() as tmp:
            check(exe, args.model, args.bundle.resolve(), mode, Path(tmp))
