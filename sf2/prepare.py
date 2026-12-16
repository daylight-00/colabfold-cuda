"""Export local Apple SimpleFold2 inputs for the standalone CUDA coordinate sampler.

Adapted from Apple SimpleFold2 (2026), see LICENSE.apple and LICENSE_MODEL.
Only reads local model directories. No inference service or MSA server is used.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from simplefold2.data.build import build_structure
from simplefold2.data.featurize import featurize, model_inputs
from simplefold2.data.msa import sample_msa_inputs
from simplefold2.data.query import load_queries, validate
from simplefold2.io.cif import write_structure
from simplefold2.model.build import load_config
from simplefold2.model.registry import CONFIGS, METADATA_DIR
from simplefold2.model.sf2 import SF2Model, weight_shards
from simplefold2.predict import Predictor, resolve_msas


def verify_model(path):
    config = load_config(path / "config.yaml")
    name = next((n for n, c in CONFIGS.items()
                 if "confidence" not in n and config == load_config(c)), None)
    if not name:
        raise ValueError("Expected a released structure checkpoint and its original config")
    files = json.loads((METADATA_DIR / f"{name}.json").read_text())["files"]
    if sorted(files) != weight_shards(path):
        raise ValueError("Unexpected structure weight shards")
    for filename, spec in files.items():
        with (path / filename).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum mismatch for {filename}")
    return name


class HostBlock(torch.nn.Module):
    """Run each original ESM-C block with temporary CUDA copies of its FP32 state."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, *args, **kwargs):
        # Keep the source intact on CPU instead of copying 6B weights back per job.
        state = {k: v.cuda() for k, v in self.block.named_parameters()}
        state.update({k: v.cuda() for k, v in self.block.named_buffers()})
        return torch.func.functional_call(self.block, state, args, kwargs, strict=True)


def stream_blocks(esmc):
    for name, child in esmc.named_children():
        if name != "transformer":
            child.cuda()
    for name, child in esmc.transformer.named_children():
        if name != "blocks":
            child.cuda()
    for index, block in enumerate(esmc.transformer.blocks):
        esmc.transformer.blocks[index] = HostBlock(block).eval()


def cif_template(array, dest):
    # Use the upstream writer for the exact atom order, bonds and chain metadata.
    import biotite.structure.io.pdbx as pdbx

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "template.cif"
        write_structure(array, np.zeros((len(array), 3)), str(path), entry_id="cf_sf2")
        cif = pdbx.CIFFile.read(path)
        site = cif.block["atom_site"]
        for axis in "xyz":
            site["Cartn_" + axis] = np.full(len(array), "@CFXYZ@")
        cif.write(path)
        text = path.read_text()
        if text.count("@CFXYZ@") != len(array) * 3:
            raise ValueError("Unexpected coordinate columns in mmCIF")
        dest.write_text(text)


def pack(arch, batch):
    def stack(*keys):
        return torch.stack([batch[k].float() for k in keys], dim=-1)

    def rope(trunk, pos):
        embedder = trunk.blocks[0].attn.pos_embedder
        return torch.view_as_real(embedder._build_freqs_cis(pos)).flatten(-2)

    res = torch.cat([stack("is_protein", "is_rna", "is_dna", "is_ligand", "is_atomized"),
                     batch["restype"].float()], -1)
    token = torch.cat([res, batch["esm_s"], batch["token_bonds_laplacian"],
                       batch["token_chiral_feats"]], -1)
    token_pos = stack("residue_index", "entity_id", "asym_id", "sym_id")
    atom_pos = torch.cat([stack("ref_space_uid"), batch["ref_pos"]], -1)
    idx = batch["atom_to_token_map"][0].long()
    rep = batch["token_rep_atom_idxs"][0].long()
    if not (torch.bincount(idx, minlength=token.size(1)) > 0).all():
        raise ValueError("Empty token")
    if not torch.equal(idx[rep], torch.arange(token.size(1), device=idx.device)):
        raise ValueError("Invalid representative atom")
    # Reserve columns 768:1536 for the noised coordinates, updated on every CUDA step.
    ref = arch.coord_embedder(batch["ref_pos"])
    atoms = torch.cat([
        ref, torch.zeros_like(ref), res[:, idx], arch.index_embedder(stack("atom_to_token_map")),
        stack("ref_charge", "ref_mask", "resolved_atom_mask", "is_atomized_atom_level"),
        batch["ref_element"], batch["ref_atom_name_chars"].flatten(-2),
    ], -1)
    return dict(atom=atoms[0], token=token[0], mapping=idx, rep=rep,
                length=batch["max_num_tokens"].log().reshape(1),
                atom_rope=rope(arch.atom_encoder, atom_pos)[0],
                token_rope=rope(arch.flow_trunk, token_pos)[0],
                mix0=arch.esm_combine[0], mix1=arch.esm_combine[1])


def save(tensors, path):
    save_file({k: v.float().contiguous().cpu() for k, v in tensors.items()}, str(path))


@torch.no_grad()
def prepare(args):
    model_name = verify_model(args.weights_dir)
    model = SF2Model.from_pretrained(str(args.weights_dir), esmc=str(args.esmc), e1=str(args.e1),
                                     device="cuda", offload_plm=True, matmul_precision="highest")
    pred = Predictor(model)
    if args.stream_esmc:
        stream_blocks(pred.esmc.model)
    else:
        pred.esmc.cuda()
    pred.e1.cuda()
    # Only the learned PLM mix and position buffers are needed on device.
    arch = model.arch
    arch.esm_combine.cuda()
    if args.confidence_dir:
        # Keep raw PLM layers for a second, independently weighted reference.
        from copy import copy

        scoring = copy(arch)
        scoring._modules = arch._modules.copy()
        shard = args.confidence_dir / "model-00001-of-00003.safetensors"
        with safe_open(shard, framework="pt") as f:
            scoring.esm_combine = torch.nn.ParameterList(
                [f.get_tensor(f"esm_combine.{i}").cuda() for i in range(2)]
            )
    arch.coord_embedder.cuda()
    arch.index_embedder.cuda()
    for trunk in (arch.atom_encoder, arch.flow_trunk):
        trunk.blocks[0].attn.pos_embedder.cuda()
    for query in load_queries(args.input):
        validate(query)
        if not query.name or Path(query.name).name != query.name or query.name in (".", ".."):
            raise ValueError("Invalid query name")
        out = args.out / query.name
        out.mkdir(parents=True, exist_ok=False)
        built = build_structure(query)
        data = featurize({k: built[k] for k in ("atom_array", "extra_info")})
        base = model_inputs(data)
        pred._check_lengths(query, base)
        msas, sources = resolve_msas(query, args.msa_mode, out)
        cif_template(data["atom_array"], out / "template.cif")
        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            esmc = pred._plm(pred.esmc, base)
        # In the speed protocol one E1 context serves all diffusion draws.
        per_pose = bool(msas) and not args.shared_msa
        seeds = range(args.seed, args.seed + args.samples) if per_pose else [args.seed]
        for seed in seeds:
            inputs = sample_msa_inputs(base, msas, np.random.default_rng(seed), n_msa=pred.n_msa,
                                       max_msa_seqlen=pred.max_msa_seqlen,
                                       max_context_tokens=pred.max_context_tokens, tokenizer=pred.tokenizer)
            batch = model.processor.preprocess_inference({**base, **inputs}, {pred.esmc_idx: esmc})
            if args.confidence_dir:
                ref = scoring._combine_esm_layers(dict(batch))
                save_file({k: v.contiguous().cpu() for k, v in ref.items() if torch.is_tensor(v)},
                          str(out / "confidence_reference.safetensors"))
            arch._combine_esm_layers(batch)
            suffix = f"_{seed}" if per_pose else ""
            save(pack(arch, batch), out / f"features{suffix}.safetensors")
            if args.gate:
                # The independent reference consumes the original, unpacked Apple features.
                save_file({k: v.contiguous().cpu() for k, v in batch.items()
                           if torch.is_tensor(v)}, str(out / f"reference{suffix}.safetensors"))
        info = dict(model=model_name, msa_mode=args.msa_mode, msa_sources=sources,
                    seeds=list(seeds) if per_pose else [], atoms=len(data["atom_array"]),
                    shared_msa_seed=args.seed if msas and args.shared_msa else None,
                    tokens=len(base["restype"]))
        (out / "job.json").write_text(json.dumps(info, indent=2) + "\n")
        print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    for arg in ("weights-dir", "esmc", "e1", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--stream-esmc", action="store_true", help="Stage one ESM-C block at a time")
    parser.add_argument("--msa-mode", choices=("single", "provided", "auto"), default="single")
    parser.add_argument("--shared-msa", action="store_true",
                        help="Sample one MSA context at --seed for all pose draws")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--gate", action="store_true", help="Also export unpacked reference features")
    parser.add_argument("--confidence-dir", type=Path,
                        help="Also prepare the independent Apple confidence test batch for native single-sequence inputs")
    args = parser.parse_args()
    if args.confidence_dir and args.msa_mode != "single":
        parser.error("--confidence-dir requires --msa-mode single")
    if args.samples < 1 or args.seed < 0:
        parser.error("Use a nonnegative seed and a positive sample count")
    if not all(p.is_dir() for p in (args.weights_dir, args.esmc, args.e1)):
        parser.error("Provide local directories for all three checkpoints")
    prepare(args)
