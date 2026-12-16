"""Score native traces with Apple SimpleFold2-Confidence at identical coordinates.

The head check fixes both latents. The trunk check fixes only the mixed PLMs
unless --reference supplies Apple batches prepared with the confidence mix.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from biotite.structure.io import pdbx
from safetensors.torch import load_file
from simplefold2.confidence.scorer import ConfidenceScorer
from simplefold2.data.build import build_structure
from simplefold2.data.featurize import featurize, model_inputs
from simplefold2.data.query import load_queries
from simplefold2.processor import ProteinEmbeddingProcessor


def compare(folder, name, result, mode):
    ref = result["summary"]
    output = json.loads((folder / (name + "_confidences.json")).read_text())

    def check_fields(a, b):
        if a.keys() != b.keys():
            raise ValueError(f"Confidence keys differ: {a.keys()} vs {b.keys()}")
        errors = []
        for key, value in a.items():
            other = b[key]
            if isinstance(value, dict):
                errors.extend(check_fields(value, other))
            elif value is None or isinstance(value, bool):
                if value != other:
                    raise ValueError(f"{key} differs")
            else:
                errors.append(abs(value - other))
        return errors

    errors = check_fields(ref, output)
    atoms = pdbx.get_structure(
        pdbx.CIFFile.read(folder / (name + "_sample_0.cif")),
        model=1,
        extra_fields=["b_factor"],
    )
    npz = np.load(folder / (name + "_pae.npz"))
    for key in ("token_chain_ids", "token_res_ids"):
        np.testing.assert_array_equal(npz[key], result[key])
    mae = {
        k: float(np.abs(result[k] - v).mean())
        for k, v in (
            ("plddt", atoms.b_factor),
            ("pae", npz["pae"]),
            ("pde", npz["pde"]),
        )
    }
    for v in [*errors, *mae.values()]:
        if not np.isfinite(v):
            raise ValueError("Nonfinite error")
    print(
        json.dumps(
            dict(
                name=name,
                mode=mode,
                **mae,
                ptm=abs(ref["ptm"] - output["ptm"]),
                iptm=None if ref["iptm"] is None else abs(ref["iptm"] - output["iptm"]),
                max_summary=max(errors),
            )
        ),
        flush=True,
    )
    if mode == "head" and max(*errors, *mae.values()) > 0.01:
        raise ValueError("Head mismatch")


@torch.inference_mode()
def check(args):
    scorer = ConfidenceScorer.from_pretrained(
        str(args.confidence_dir), device="cpu", matmul_precision="highest"
    )
    scorer.set_atom_attention("sdpa")
    scorer.processor = SimpleNamespace(device=torch.device("cpu"), scale=16.0)
    forward = scorer.confidence_logits
    for path in args.examples:
        for q in load_queries(path):
            built = build_structure(q)
            data = featurize({k: built[k] for k in ("atom_array", "extra_info")})
            base = model_inputs(data)
            ctx = scorer.prepare(data, base)
            n = len(ctx["asym"])

            def batch_native(feats, cached_plm, base=base):
                # All reference features are built by Apple except the two mixed PLMs.
                proc = ProteinEmbeddingProcessor(
                    device="cpu", embedder=None, **scorer.config["processor"]
                )
                proc._stash_esm_layers = lambda *args, **kwargs: None
                batch = proc.preprocess_inference(dict(base))
                batch["esm_s"] = torch.from_numpy(read("token", 4137)[:, :, 37:3877])
                return batch

            scorer.processor.preprocess_inference = batch_native
            for seed in args.seeds:
                name = f"{q.name}_seed_{seed}"
                folder = args.out / q.name / f"seed_{seed}"

                def read(key, width, folder=folder, n=n):
                    return np.fromfile(
                        folder / f"confidence_{key}.f32", np.float32
                    ).reshape(1, n, width)

                coords = pdbx.get_structure(
                    pdbx.CIFFile.read(folder / (name + "_sample_0.cif")), model=1
                ).coord

                def head(c, feats, cache, x, base=base):
                    inputs = {
                        k: base[k][None]
                        for k in ("residue_index", "entity_id", "asym_id", "sym_id")
                    }
                    inputs.update(
                        token_to_rep_atom=c["token_to_rep_atom"],
                        atom_to_tokatom_idx=c["atom_to_tokatom_idx"],
                        atom_to_token_map=c["a2t"],
                    )
                    return scorer.head(
                        torch.from_numpy(read("encoding", 2048)),
                        torch.from_numpy(read("flow", 2048)),
                        x[None],
                        inputs,
                    )

                scorer.confidence_logits = head
                compare(
                    folder, name, scorer.score(ctx, {}, {}, coords, dense=True), "head"
                )
                if not args.head_only:
                    scorer.confidence_logits = forward
                    if args.reference:
                        batch = load_file(
                            args.reference / q.name / "confidence_reference.safetensors"
                        )
                        scorer.processor.preprocess_inference = lambda *a, batch=batch, **kw: batch
                    compare(
                        folder,
                        name,
                        scorer.score(ctx, {}, {}, coords, dense=True),
                        "apple" if args.reference else "trunk",
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confidence-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--reference", type=Path)
    p.add_argument("--head-only", action="store_true")
    p.add_argument("examples", nargs="+", type=Path)
    check(p.parse_args())
