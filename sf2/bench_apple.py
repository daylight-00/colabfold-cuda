"""Time Apple's SF2 structure model with BF16 autocast and compiled trunks.

Use reference.safetensors from prepare.py --gate, one feature file per job.
This is a benchmark of the released model with an attention dtype fix.
"""
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file
from simplefold2.geometry import center_coords
from simplefold2.model import layers, sampler
from simplefold2.model.build import build_architecture, load_config
from torch.nn.attention.flex_attention import flex_attention


def local_attention(mask, size, window):
    # Construct Apple's static mask outside the compiled trunk. The FP32
    # RMSNorm scale promotes Q and K while autocast leaves V in BF16.
    def apply(q, k, v, n_queries, n_keys, separate_cache=False):
        assert (n_queries, n_keys) == window and q.size(-2) == size
        assert not separate_cache and v.dtype == torch.bfloat16
        return flex_attention(q.to(v.dtype), k.to(v.dtype), v, block_mask=mask)
    return apply


class PoseRNG:
    """Give each pose its own Philox stream for initial and churn noise."""

    def __init__(self, seed, count, trace=False):
        self.draws = [] if trace else None
        self.streams = [torch.Generator(device="cuda").manual_seed(seed + i) for i in range(count)]
        self.calls = 0

    def __getattr__(self, attr):
        return getattr(torch, attr)

    def randn(self, shape, *, generator, **options):
        assert generator is self and shape[0] == len(self.streams)
        self.calls += 1
        value = torch.cat([torch.randn((1, *shape[1:]), generator=g, **options) for g in self.streams])
        if self.draws is not None:
            self.draws.append(value)
        return value


def share_encoder(encode):
    # One MSA draw, one encoding per batch. Expand the invariant outputs.
    def shared(features, cond, pos):
        first = {k: x[:1] for k, x in features.items()}
        latent, res = encode(first, cond[:1], pos[:1])
        return latent.expand(len(cond), -1, -1), res.expand(len(cond), -1, -1)
    return shared


def load_model(directory):
    cfg = load_config(directory / "config.yaml")
    with torch.device("meta"):
        model = build_architecture(cfg)
    weights = {}
    for file in sorted(directory.glob("model*.safetensors")):
        weights.update(load_file(file))
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().cuda(), cfg


def write_cifs(template, coords, dest, name, seed):
    parts = template.split("@CFXYZ@")
    for i, pose in enumerate(coords):
        assert len(parts) == pose.size + 1
        body = "".join(a + f"{v:.8f}" for a, v in zip(parts, pose.flat)) + parts[-1]
        (dest / f"{name}_seed_{seed+i}.cif").write_text(body)


@torch.no_grad()
def run(args):
    torch.set_float32_matmul_precision("medium")
    model, cfg = load_model(args.weights_dir)
    windows = {(m.mask_n_queries, m.mask_n_keys) for m in (model.atom_encoder, model.atom_decoder)}
    assert len(windows) == 1 and all(m.local_attn_impl == "flex" for m in (model.atom_encoder, model.atom_decoder))
    window = windows.pop()
    if not args.serial:
        model._encoder_forward = share_encoder(model._encoder_forward)
    for name in ("encoding_trunk", "atom_encoder", "flow_trunk", "atom_decoder"):
        setattr(model, name, torch.compile(getattr(model, name), dynamic=False, fullgraph=True))
    engine = sampler.build_sampler(**cfg["sampler"], num_timesteps=args.steps, progress=False)
    engine.setup(model)
    for job in args.jobs:
        dest = args.out / job.name
        dest.mkdir(parents=True, exist_ok=False)
        meta = json.loads((job / "job.json").read_text())
        if meta["seeds"]:
            raise ValueError("Prepare a shared context with --gate for this comparison")
        size = meta["atoms"]
        template = (job / "template.cif").read_text()
        start = time.perf_counter()
        mask = layers._local_block_mask(size, *window, "cuda:0")
        records = []
        first = {}
        forward = model.forward

        def capture(**kwargs):
            result = forward(**kwargs)
            if not first:
                first.update(noised=kwargs["noised_pos"], velocity=result["predict_velocity"])
            return result

        with patch.object(layers, "_flex_local_attention", local_attention(mask, size, window)):
            for trial in range(args.repeats + 1):
                engine.model_fn = capture if trial == 0 else forward
                torch.cuda.synchronize()
                if trial:
                    start = time.perf_counter()
                batch = load_file(job / "reference.safetensors", device="cuda")
                if args.serial:
                    # Released one-sample call pattern with no sampler or encoding adapter.
                    poses = []
                    for seed in range(args.seed, args.seed + args.samples):
                        gen = torch.Generator(device="cuda").manual_seed(seed)
                        noise = torch.randn(batch["coords"].shape, device="cuda", generator=gen)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            result = engine.sample(noise, batch, generator=gen)
                        poses.append(center_coords(result["denoised_coords"], batch["atom_pad_mask"]) * 16)
                    xyz = torch.cat(poses).cpu().numpy()
                else:
                    batch = {k: x.expand(args.samples, *x.shape[1:]) for k, x in batch.items()}
                    rng = PoseRNG(args.seed, args.samples, trial == 0 and args.trace_noise)
                    noise = rng.randn(batch["coords"].shape, device="cuda", generator=rng)
                    with patch.object(sampler, "torch", rng), torch.autocast("cuda", dtype=torch.bfloat16):
                        result = engine.sample(noise, batch, generator=rng)
                    assert rng.calls == args.steps + 1
                    xyz = (center_coords(result["denoised_coords"], batch["atom_pad_mask"]) * 16).cpu().numpy()
                calc = time.perf_counter() - start
                if trial:
                    write_cifs(template, xyz, dest, job.name, args.seed)
                elapsed = time.perf_counter() - start
                assert np.isfinite(xyz).all()
                if trial == 0:
                    if not args.serial and args.trace_noise:
                        np.save(dest / "noise.npy", torch.stack(rng.draws).cpu().numpy())
                    np.savez(dest / "first.npz", **{k: v.float().cpu().numpy() for k, v in first.items()})
                    previous = xyz
                diff = float(np.abs(xyz - previous).max())
                counters = torch._dynamo.utils.counters
                record = dict(job=job.name, trial=trial, seconds=elapsed, compute=calc, max_diff=diff,
                              mode="serial" if args.serial else "batch", samples=args.samples,
                              seed=args.seed, steps=args.steps,
                              graphs=counters["stats"]["unique_graphs"], breaks=sum(counters["graph_break"].values()),
                              gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                              peak_bytes=torch.cuda.max_memory_allocated())
                records.append(record)
                print(json.dumps(record), flush=True)
                (dest / "timing.json").write_text(json.dumps(records, indent=2))
                np.save(dest / f"xyz{trial}.npy", xyz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--serial", action="store_true", help="Call the Apple sampler once per seed")
    parser.add_argument("--trace-noise", action="store_true", help="Save batched warm-up noise for a Philox audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("jobs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.serial and args.trace_noise:
        parser.error("--trace-noise requires batched sampling")
    if min(args.samples, args.steps, args.repeats) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed")
    run(args)
