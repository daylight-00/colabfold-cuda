"""GPU regression test using the repository fixture and a local AF3 bundle."""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--family", default="af3")
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "features").mkdir()
        family = f"--family={args.family}"
        fixture = root / "fixtures/bioemu2/6mrr.json"
        source = f"--job={fixture}"
        if args.family != "af3":
            source = "--sequence=" + json.loads(fixture.read_text())["sequences"][0]["protein"]["sequence"]
        subprocess.run([root / "cpp/featurise/af3-featurise", "features", "--no-weights", family, source],
                       cwd=work, check=True)
        base = [root / "cf-af3", "features", f"--bundle={args.bundle.resolve()}",
                family, "--exact" if args.exact else "--fast", "--no-fp8", "--recycles=1", "--steps=2", "--seed=1"]
        for name, flag in [("full", "--save-embeddings"), ("only", "--embeddings-only")]:
            subprocess.run([*base, flag, f"--out={name}.pdb"], cwd=work, check=True)
        for kind in ("pair", "single"):
            suffix = f"_{kind}_embeddings.npy"
            if not filecmp.cmp(work / ("full" + suffix), work / ("only" + suffix), shallow=False):
                raise AssertionError(f"{kind} output changed")
        if sorted(p.name for p in work.glob("only*")) != [
            "only_pair_embeddings.npy", "only_single_embeddings.npy"
        ]:
            raise AssertionError("unexpected side effects")
        for flags in [["--pair-precision=fp32"], ["--embeddings-only", "--samples=2"],
                      ["--embeddings-only", "--save-distogram"]]:
            result = subprocess.run([*base, *flags, "--out=invalid.pdb"], cwd=work, capture_output=True)
            if not result.returncode or b"--embeddings-only" not in result.stderr:
                raise AssertionError(flags)


if __name__ == "__main__":
    main()
