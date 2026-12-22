"""Check cf-af3 sampling arguments in direct and batch jobs with a local AF3 bundle."""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cmd = [root / "cf-af3", f"--weights={args.bundle.resolve()}", "--steps=8", "--recycles=1"]
    job = "--job=job.json"
    invalid = {
        "--seeds": ("2,,3", "", ",2", "2,", "2,x", "-1", "18446744073709551616"),
        "--seed": ("7x", "", "-1", "18446744073709551616"),
        "--samples": ("2x", "", "0", "-1", "999999999999"),
    }
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "job.json").write_bytes((root / "fixtures/bioemu2/6mrr.json").read_bytes())
        lines = []
        for flag, values in invalid.items():
            for value in values:
                arg = f"{flag}={value}"
                r = subprocess.run([*cmd, job, arg, "--out=bad.cif"], cwd=work, capture_output=True, text=True)
                assert r.returncode == 1 and flag + " requires" in r.stderr, (arg, r.stderr)
                lines.append(f"bad{len(lines)}.cif {job} {arg}\n")
        # An invalid line must not prevent the next job from running.
        lines.append(f"good.cif {job} --samples=1 --seeds=0,7\n")
        (work / "jobs").write_text("".join(lines))
        r = subprocess.run([*cmd, "--batch=jobs"], cwd=work, capture_output=True, text=True)
        assert r.returncode == 1 and not list(work.glob("bad*")), (r.stdout, r.stderr)
        for flag, values in invalid.items():
            assert (r.stdout + r.stderr).count(flag + " requires") == len(values), flag
        with (work / "good_ranking_scores.csv").open() as f:
            assert [row["seed"] for row in csv.DictReader(f)] == ["0", "7"]


if __name__ == "__main__":
    main()
