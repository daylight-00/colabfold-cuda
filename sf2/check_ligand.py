"""Check the Apple CDK2 example against the same sampler on prepared inputs.

Report both a single mapping and the minimum over all stereo-preserving mappings.
The ligand is never fitted separately. Only the protein determines the transform.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from biotite.structure.io import pdbx
from rdkit import Chem
from safetensors.numpy import load_file


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(folder, seed, mol):
    file = folder / f"seed_{seed}" / f"{folder.name}_seed_{seed}_sample_0.cif"
    atoms = pdbx.get_structure(pdbx.CIFFile.read(file), model=1)
    protein = atoms[atoms.chain_id == "A"]
    ligand = atoms[atoms.chain_id == "L"]
    require(
        len(protein) == 2397 and len(ligand) == 13 and len(atoms) == 2410,
        "Unexpected CDK2 layout",
    )
    require(np.isfinite(atoms.coord).all(), "Nonfinite coordinates")
    require(
        list(ligand.element) == [a.GetSymbol().upper() for a in mol.GetAtoms()],
        "Ligand atom order",
    )
    ids = list(zip(protein.res_id, protein.res_name, protein.atom_name, strict=True))
    return ids, protein.coord.astype(float), ligand.coord.astype(float)


def distances(test, ref, mappings):
    ids, a, x = test
    other, b, y = ref
    require(ids == other, "Protein atom order")
    ac, bc = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ac).T @ (b - bc))
    u[:, -1] *= np.linalg.det(u @ vt)
    aligned = (x - ac) @ (u @ vt) + bc
    errors = np.sqrt(np.mean(np.sum((aligned[mappings] - y) ** 2, axis=-1), axis=-1))
    return errors[0], errors.min()


def report(folder, ref, mol, canonical):
    mappings = np.array(
        mol.GetSubstructMatches(canonical, uniquify=False, useChirality=True)
    )
    require(
        mappings.shape == (12, 13),
        "Expected 12 full stereo-preserving CDK2 ligand mappings",
    )
    values = np.array(
        [
            distances(read(folder, seed, mol), read(ref, seed, canonical), mappings)
            for seed in range(42, 47)
        ]
    )
    print(
        folder.name,
        "first / symmetry-corrected RMSD (A)",
        np.round(values, 4).tolist(),
        "medians",
        np.round(np.median(values, axis=0), 4).tolist(),
    )
    return values


def check(args, root):
    query = json.loads(args.example.read_text())["queries"]["cdk2_smiles_ligand"]
    ligand = query["chains"][1]
    raw = Chem.MolFromSmiles(ligand["smiles"])
    ligand["smiles"] = Chem.MolToSmiles(raw, isomericSmiles=True)
    canonical = Chem.MolFromSmiles(ligand["smiles"])
    ordered = root / "ordered.json"
    ordered.write_text(json.dumps({"queries": {"ordered": query}}))
    ref = root / "prepared"
    ref.symlink_to(args.prepared.resolve(), target_is_directory=True)
    reference = load_file(ref / "features.safetensors")["token"]
    require(
        reference.shape == (311, 4137),
        "Expected the single-sequence Apple CDK2 example",
    )
    cmd = [
        str(args.binary.resolve()),
        f"--weights-dir={args.weights_dir}",
        f"--e1={args.e1}",
        f"--esmc={args.esmc}",
        f"--ligand-lapack={args.lapack.resolve()}",
        "--seed=42",
        "--steps=200",
        "--samples=5",
        "--trace",
        f"--job={ordered}",
        f"--job={ref}",
        f"--job={args.example}",
        f"--out={root}/out",
    ]
    if args.rdkit:
        cmd.append(f"--ligand-rdkit={args.rdkit.resolve()}")
    subprocess.run(cmd, check=True, env={**os.environ, "PATH": "", "PYTHONPATH": ""})
    out = root / "out"
    actual = np.fromfile(out / "ordered/token.f32", np.float32).reshape(reference.shape)
    modes = (slice(-13, None), slice(3877, 4133))
    delta = np.max(np.abs(actual[modes] - reference[modes]))
    print("Maximum absolute spectral feature difference", delta)
    if args.rdkit:
        raw = canonical
        features = load_file(ref / "features.safetensors")
        for key in ("atom", "atom_rope", "token", "token_rope"):
            ref_values = features[key]
            native = np.fromfile(
                out / "cdk2_smiles_ligand" / (key + ".f32"), np.float32
            ).reshape(ref_values.shape)
            other = np.fromfile(out / "ordered" / (key + ".f32"), np.float32).reshape(
                ref_values.shape
            )
            np.testing.assert_allclose(
                native[-13:], ref_values[-13:], atol=1e-4, rtol=0
            )
            np.testing.assert_array_equal(native[-13:], other[-13:])
    report(out / "cdk2_smiles_ligand", out / "prepared", raw, canonical)
    report(out / "ordered", out / "prepared", canonical, canonical)
    require(
        delta < 1e-4,
        "Spectral basis differs from this Apple reference. Check LAPACK build and atom order.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights-dir", "e1", "esmc", "lapack", "example", "prepared"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rdkit", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("./cf-sf2"))
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp))
