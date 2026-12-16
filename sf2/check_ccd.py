"""Compare matched CCD inputs and structures to Apple-prepared jobs replayed in cf-sf2."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx
from check_ligand import distances, require
from safetensors.numpy import load_file


def read(path, seed):
    file = path / f"seed_{seed}" / f"{path.name}_seed_{seed}_sample_0.cif"
    atoms = pdbx.get_structure(pdbx.CIFFile.read(file), model=1)
    require(np.isfinite(atoms.coord).all(), "Nonfinite coordinates")
    p, l = atoms[~atoms.hetero], atoms[atoms.hetero]
    require(len(p) > 3 and len(l) > 0, "Missing atoms")
    ids = [(a.chain_id, a.res_id, a.res_name, a.atom_name) for a in p]
    ids.extend((a.chain_id, a.res_name, a.atom_name, a.element) for a in l)
    return ids, p.coord.astype(float), l.coord.astype(float)


def compare(ref, test, prepared, seeds):
    f = load_file(prepared / "features.safetensors")
    token, atom = f["token"], f["atom"]
    mask = token[:, 3] > 0
    ligand = mask[f["mapping"].astype(int).ravel()]
    require(mask.sum() == ligand.sum() > 0, "Expected atomized ligands")
    error = {}
    for k in ("atom", "atom_rope", "token", "token_rope", "rep", "mapping"):
        diff = np.abs(
            np.fromfile(test / (k + ".f32"), np.float32).reshape(f[k].shape) - f[k]
        )
        require(np.isfinite(diff).all(), "Nonfinite feature")
        if k in ("rep", "mapping"):
            require(diff.max() == 0, "Mismatched representative or atom map")
        elif k == "token":
            error["spectral"] = diff[mask, 3877:4133].max()
            error["stereo"] = diff[mask, 4133:].max()
            error["token_type"] = diff[mask, :3877].max()
        elif k == "atom":
            error["conformer"] = diff[ligand, :768].max()
            error["identity"] = diff[ligand, 1536:].max()
        else:
            error[k] = diff[ligand if k == "atom_rope" else mask].max()
    require(len(atom) == len(ligand), "Atom count")
    for seed in seeds:
        a, b = read(test, seed), read(ref, seed)
        require(len(a[2]) == mask.sum(), "Unexpected ligand size")
        rmsd = distances(a, b, np.arange(len(a[2]))[None])[0]
        yield dict(job=test.name, seed=seed, ligand_rmsd_A=rmsd, **error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["native", "reference", "prepared"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = p.parse_args()
    rows = []
    jobs = sorted(d.name for d in args.reference.iterdir() if d.is_dir())
    require(len(jobs) > 0, "No reference jobs")
    for name in jobs:
        rows.extend(
            compare(
                args.reference / name,
                args.native / name,
                args.prepared / name,
                args.seeds,
            )
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
