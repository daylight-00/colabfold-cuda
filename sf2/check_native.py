"""Native CLI regression for Apple's monomer_ubiquitin example, 155M, sm_80+.

No Python code runs in the predictor. The prepared directory is only an oracle.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def error(value, ref):
    return float(np.linalg.norm(value - ref) / np.linalg.norm(ref))


def pose(folder):
    return next((folder / "seed_42").glob("*.cif"))


def atoms(folder):
    rows = [
        line.split()
        for line in pose(folder).read_text().splitlines()
        if line.startswith("ATOM ")
    ]
    ids = [(r[2], r[4], r[5], r[7]) for r in rows]
    xyz = np.array([r[-4:-1] for r in rows], dtype=np.float64)
    require(
        xyz.shape == (601, 3) and np.isfinite(xyz).all(),
        "Invalid ubiquitin coordinates",
    )
    return ids, xyz - xyz.mean(0)


def compare(a, b, reference):
    for key, v in load_file(reference / "features.safetensors").items():
        actual = np.fromfile(a / (key + ".f32"), np.float32).reshape(v.shape)
        if key == "token":
            for name, sl in [
                ("Profluent-E1", slice(37, 1317)),
                ("ESM-C", slice(1317, 3877)),
            ]:
                rel = error(actual[:, sl], v[:, sl])
                print(f"{name} relative L2 {rel:.6g}")
                require(rel < 0.025, f"{name} mix drift")
            actual, v = (np.delete(x, np.s_[37:3877], axis=1) for x in (actual, v))
        np.testing.assert_allclose(
            actual, v, atol=2e-5, rtol=0, equal_nan=False, err_msg=key
        )
    velocity = [np.fromfile(f / "seed_42/velocity.f32", np.float32) for f in (a, b)]
    require(error(*velocity) < 0.01, "First velocity drift")
    ids, x = atoms(a)
    other, y = atoms(b)
    require(ids == other, "Changed atom identities")
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ vt)
    rmsd = np.sqrt(np.mean(np.sum((x @ u @ vt - y) ** 2, axis=1)))
    print(f"Aligned protein RMSD {rmsd:.6g} A")
    require(rmsd < 0.25, "Coordinate drift")


def run(args, root):
    source = args.example.resolve()
    seq = json.loads(source.read_text())["queries"]["ubiquitin"]["chains"][0][
        "sequence"
    ]
    fasta = root / "repeat.fa"
    fasta.write_text(f">repeat\n{seq}\n")
    ref = root / "reference"
    ref.symlink_to(args.prepared.resolve(), target_is_directory=True)
    out = root / "out"
    base = [
        str(args.binary.resolve()),
        f"--weights-dir={args.weights_dir}",
        f"--e1={args.e1}",
        f"--esmc={args.esmc}",
        f"--out={out}",
    ]
    env = {**os.environ, "PATH": "", "PYTHONPATH": ""}
    for args_bad in [
        ["--sequence=ACDX"],
        ["--sequence=A:"],
        ["--sequence=A", "--sequence=C"],
        ["--sequence=AA", "--plm-cache=bad"],
    ]:
        bad = subprocess.run(base + args_bad, env=env, capture_output=True, check=False)
        require(
            bad.returncode == 1 and not out.exists(),
            f"Expected input rejection {args_bad}",
        )
    subprocess.run(
        base
        + [
            f"--job={source}",
            f"--job={ref}",
            f"--job={fasta}",
            "--trace",
            "--samples=1",
            "--steps=200",
        ],
        env=env,
        check=True,
    )
    a = out / "ubiquitin"
    require(
        pose(a).read_bytes() == pose(out / "repeat").read_bytes(),
        "Warm repeat changed output",
    )
    compare(a, out / "reference", ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights-dir", "esmc", "e1", "example", "prepared"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("./cf-sf2"))
    with tempfile.TemporaryDirectory() as temp:
        run(parser.parse_args(), Path(temp))
