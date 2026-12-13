"""Regression gate for native ESM3 residue extraction against a local FP32 SDK."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from native import protein_from_pdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    pdb = args.snapshot.resolve() / "data/1utn.pdb"
    protein = protein_from_pdb(pdb)
    seq, xyz = protein["sequence"], protein["coordinates"]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        cli = [root / "cf-plm", "--model=esm3-small", f"--bundle={args.bundle.resolve()}"]

        def extract(name, sequence, coords=None):
            inp = "--sequence=" + sequence
            if coords is not None:
                data = [[v.tolist() if np.isfinite(v).all() else None for v in row] for row in coords]
                path = work / (name + ".json")
                path.write_text(json.dumps(dict(sequence=sequence, coordinates=data), allow_nan=False))
                inp = "--input=" + path.name
            subprocess.run([*cli, inp, "--out=" + name], cwd=work, check=True)
            files = list(work.glob(name + "_*"))
            if files != [work / (name + "_embeddings.npy")]:
                raise AssertionError(files)
            result = np.load(files[0])
            if result.shape != (len(sequence), 1536) or result.dtype != np.float32:
                raise AssertionError(name)
            return result

        def check(name, actual, payload):
            path = work / (name + ".ref.json")
            # The Python SDK accepts NaN for absent atoms.
            path.write_text(json.dumps(payload))
            subprocess.run([sys.executable, root / "cf-esm3", "forward", path, work / name,
                            "--snapshot", args.snapshot.resolve(), "--precision", "fp32"], check=True)
            target = np.load(work / name / "embeddings.npy")[0, 1:-1]
            err = np.linalg.norm(actual - target) / np.linalg.norm(target)
            print(name, actual.shape, "relative L2", err, flush=True)
            if not err < 1e-4:
                raise AssertionError(name)

        check("sequence", extract("sequence", seq), dict(sequence=seq))
        actual = extract("atom37", seq, xyz)
        np.testing.assert_array_equal(actual, extract("backbone", seq, xyz[:, :3]))
        check("structure", actual, dict(sequence=seq, coordinates=xyz.tolist()))
        # Cross the 256-query encoder chunk boundary and omit one frame.
        extended = np.concatenate([xyz, xyz[:40] + 150])
        extended[10] = np.nan
        long_seq = seq + seq[:40]
        check("extended", extract("extended", long_seq, extended),
              dict(sequence=long_seq, coordinates=extended.tolist()))
        for content in ('{"sequence":"X","coordinates":[]}', '{"sequence":"X","coordinates":[[1,2,3]]}',
                        '{"sequence":"X","sequence":"X"}', '{"sequence":"A|A"}'):
            (work / "bad.json").write_text(content)
            result = subprocess.run([*cli, "--input=bad.json"], cwd=work, capture_output=True)
            if result.returncode != 1 or b"cf-plm:" not in result.stderr:
                raise AssertionError(content)


if __name__ == "__main__":
    main()
