"""Compare native generation to Apple's FP32 sampler on the SAME prepared features."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from biotite.structure.io.pdbx import CIFFile
from safetensors.torch import load_file
from simplefold2.geometry import center_coords
from simplefold2.model.build import build_architecture, load_config
from simplefold2.model.sampler import build_sampler
from simplefold2.model.sf2 import load_weights


def read_pose(path, template):
    site = CIFFile.read(path).block["atom_site"]
    ref = CIFFile.read(template).block["atom_site"]
    for key in ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id", "type_symbol"):
        np.testing.assert_array_equal(site[key].as_array(str), ref[key].as_array(str))
    xyz = np.stack([site["Cartn_" + k].as_array(float) for k in "xyz"], axis=-1)
    assert np.isfinite(xyz).all()
    return xyz


@torch.no_grad()
def reference(model, sampler, batch, seed):
    first = {}

    def capture(module, args, kwargs, result):
        if not first:
            first["input"] = kwargs["noised_pos"][0].cpu().numpy()
            first["velocity"] = result["predict_velocity"][0].cpu().numpy()

    # Apple binds model.forward directly. Call through Module to capture one step.
    sampler.model_fn = model
    hook = model.register_forward_hook(capture, with_kwargs=True)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn(batch["coords"].shape, device="cuda", generator=rng)
    try:
        out = sampler.sample(noise, batch, generator=rng)
    finally:
        hook.remove()
    xyz = center_coords(out["denoised_coords"], batch["atom_pad_mask"]) * 16
    return first, xyz[0].cpu().numpy()


def check_bf16(args, root):
    # Compare replay against exactly the same arithmetic, independently of
    # the strict FP32 gate. Use separate processes to exercise cold capture.
    command = [str(args.binary.resolve()), f"--weights-dir={args.weights_dir}", "--bf16",
               f"--seed={args.seed}", f"--steps={args.steps}", f"--samples={args.samples}"]
    jobs = [f"--job={job}" for job in args.jobs]
    modes = [[], ["--fp32-attention"], ["--fast"]]
    if args.samples > 1 and all(not json.loads((job / "job.json").read_text())["seeds"] for job in args.jobs):
        modes.extend([["--fast", f"--pose-batch={n}"] for n in sorted({2, min(5, args.samples)})])
    for extra in modes:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            eager, graph = Path(tmp) / "eager", Path(tmp) / "graph"
            subprocess.run(command + extra + [f"--out={eager}"] + jobs, check=True)
            subprocess.run(command + extra + [f"--out={graph}", "--graph"] + jobs[::-1], check=True)
            for job in args.jobs:
                seen = set()
                for seed in range(args.seed, args.seed + args.samples):
                    rel = Path(job.name) / f"seed_{seed}" / f"{job.name}_seed_{seed}_sample_0.cif"
                    read_pose(eager / rel, job / "template.cif")
                    content = (eager / rel).read_bytes()
                    if content in seen:
                        raise RuntimeError(f"Duplicate seed coordinates for {rel}")
                    seen.add(content)
                    if content != (graph / rel).read_bytes():
                        raise RuntimeError(f"Graph changed {rel}")


def check_seed_order(args, root, command, jobs):
    # A matching graph alone cannot detect a swapped seed or a bad tail.
    # Check every pose against its own unbatched FP32 output.
    if args.samples < 2 or any(json.loads((j / "job.json").read_text())["seeds"] for j in args.jobs):
        return
    for width in sorted({2, min(5, args.samples)}):
        dest = root / f"batch-{width}"
        subprocess.run(command + [f"--out={dest}", "--graph", f"--pose-batch={width}"] + jobs, check=True)
        for job in args.jobs:
            for seed in range(args.seed, args.seed + args.samples):
                rel = Path(job.name) / f"seed_{seed}" / f"{job.name}_seed_{seed}_sample_0.cif"
                ref = read_pose(root / rel, job / "template.cif")
                actual = read_pose(dest / rel, job / "template.cif")
                rmsd = np.sqrt(np.sum((actual - ref)**2, axis=1).mean())
                if rmsd >= args.max_rmsd:
                    raise RuntimeError(f"Batch {width} changed {rel} by {rmsd:g} A")


def main(args):
    with tempfile.TemporaryDirectory() as tmp:
        if args.check_bf16:
            check_bf16(args, tmp)
        command = [str(args.binary.resolve()), f"--weights-dir={args.weights_dir}",
                   f"--seed={args.seed}", f"--steps={args.steps}", f"--samples={args.samples}"]
        jobs = [f"--job={job}" for job in args.jobs]
        subprocess.run(command + [f"--out={tmp}", "--trace"] + jobs, check=True)
        if args.check_bf16:
            check_seed_order(args, Path(tmp), command, jobs)
        # A warm repeat after different inputs must reproduce the cold pose.
        cold = args.jobs[0]
        other = Path(tmp) / ".warm"
        subprocess.run([str(args.binary.resolve()), f"--weights-dir={args.weights_dir}", f"--out={other}",
                        f"--seed={args.seed}", f"--steps={args.steps}", "--samples=1",
                        *(f"--job={j}" for j in args.jobs[1:]), f"--job={cold}"], check=True)
        relative = Path(cold.name) / f"seed_{args.seed}" / f"{cold.name}_seed_{args.seed}_sample_0.cif"
        if (other / relative).read_bytes() != (Path(tmp) / relative).read_bytes():
            raise RuntimeError("Warm run changed the first pose")
        # Load the reference only after the native process releases its weights.
        torch.set_float32_matmul_precision("highest")
        cfg = load_config(args.weights_dir / "config.yaml")
        with torch.device("meta"):
            model = build_architecture(cfg)
        model.load_state_dict(load_weights(args.weights_dir), strict=True, assign=True)
        model.eval().cuda()
        for trunk in (model.atom_encoder, model.atom_decoder):
            trunk.local_attn_impl = args.attention
        sampler = build_sampler(**cfg["sampler"], num_timesteps=args.steps, progress=False)
        sampler.setup(model)
        for job in args.jobs:
            info = json.loads((job / "job.json").read_text())
            for seed in range(args.seed, args.seed + args.samples):
                suffix = f"_{seed}" if info["seeds"] else ""
                batch = load_file(job / f"reference{suffix}.safetensors", device="cuda")
                expected, xyz = reference(model, sampler, batch, seed)
                folder = Path(tmp) / job.name / f"seed_{seed}"
                actual = read_pose(folder / f"{job.name}_seed_{seed}_sample_0.cif", job / "template.cif")
                errors = {}
                for key, ref in expected.items():
                    value = np.fromfile(folder / f"{key}.f32", np.float32).reshape(ref.shape)
                    errors[key + "_max"] = float(np.max(np.abs(value - ref)))
                d2 = np.sum((actual - xyz)**2, axis=1)
                errors["xyz_rmsd_A"] = float(np.sqrt(d2.mean()))
                ligand = batch["is_ligand"][0, batch["atom_to_token_map"][0].long()].bool().cpu().numpy()
                if ligand.any():
                    errors["ligand_rmsd_A"] = float(np.sqrt(d2[ligand].mean()))
                print(job.name, seed, errors, flush=True)
                if not (errors["input_max"] < 2e-6 and errors["velocity_max"] < 2e-4
                        and errors["xyz_rmsd_A"] < args.max_rmsd
                        and errors.get("ligand_rmsd_A", 0.) < args.max_rmsd):
                    raise RuntimeError("Native/reference comparison outside tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "cf-sf2")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--check-bf16", action="store_true",
                        help="Check BF16 graph replay, including fast and shared-feature pose batches")
    parser.add_argument("--attention", choices=("sdpa", "flex"), default="sdpa")
    parser.add_argument("--max-rmsd", type=float, default=0.01, help="Unaligned overall and ligand RMSD limits in Angstrom")
    main(parser.parse_args())
