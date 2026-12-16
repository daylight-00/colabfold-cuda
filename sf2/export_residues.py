"""Regenerate the native standard residue dictionary using Apple's local featurizer."""

import json
import tempfile
from pathlib import Path

from simplefold2.data.build import build_structure
from simplefold2.data.featurize import featurize
from simplefold2.data.query import load_queries


def main():
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    chain = {"molecule_type": "protein", "chain_ids": "A", "sequence": alphabet}
    with tempfile.TemporaryDirectory() as folder:
        query = Path(folder) / "standard.json"
        query.write_text(json.dumps({"queries": {"standard": {"chains": [chain]}}}))
        data = build_structure(next(iter(load_queries(query))))
        atoms = featurize({k: data[k] for k in ("atom_array", "extra_info")})
    f = atoms["feats"]
    print(
        "// Standard heavy atoms from Apple SimpleFold2. Regenerate with sf2/export_residues.py."
    )
    print("// Reference coordinates in thousandths of an angstrom before SF2 scaling.")
    for i, aa in enumerate(alphabet):
        indices = (f["atom_to_token_map"] == i).nonzero().flatten().tolist()
        rep = indices.index(int(f["token_rep_atom_idxs"][i]))
        res = atoms["atom_array"].res_name[indices[0]]
        restype = int(f["restype"][i].float().argmax())
        print(f"    {{'{aa}', \"{res}\", {restype}, {rep}, {{")
        for j in indices:
            name = atoms["atom_array"].atom_name[j]
            xyz = ", ".join(str(round(float(v) * 1000)) for v in f["ref_pos"][j])
            charge = int(f["ref_charge"][j])
            print(f'        {{"{name}", {charge}, {{{xyz}}}}},')
        print("    }},")


if __name__ == "__main__":
    main()
