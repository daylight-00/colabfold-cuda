"""Export ESM3 Small Open embedding weights for cf-plm from a local biohub/esm3-sm-open-v1 snapshot.

    pip install torch numpy zstandard
    W="$SNAPSHOT/data/weights"
    python3 dev/tools/export_esm3.py "$W/esm3_sm_open_v1.pth" ~/.cache/localfold/af3am-esm3 --encoder "$W/esm3_structure_encoder_v0.pth"

The destination must be new. The blob preserves checkpoint dtypes and includes the structure encoder.
Use --int8 with a separate destination to quantize only the four large projections in each transformer block.
"""
import argparse
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

try:
    from compression import zstd
    def compressed(path):
        return zstd.open(path, "wb", level=1)
except ImportError:
    import zstandard as zstd
    def compressed(path):
        return zstd.open(str(path), "wb", cctx=zstd.ZstdCompressor(level=1))


BLOCK = {
    "attn.layernorm_qkv.0.weight": "attn_norm/scale",
    "attn.layernorm_qkv.0.bias": "attn_norm/offset",
    "attn.layernorm_qkv.1.weight": "qkv/weights",
    "attn.q_ln.weight": "q_norm/scale",
    "attn.k_ln.weight": "k_norm/scale",
    "attn.out_proj.weight": "attn_out/weights",
    "ffn.0.weight": "ffn_norm/scale",
    "ffn.0.bias": "ffn_norm/offset",
    "ffn.1.weight": "fc1/weights",
    "ffn.3.weight": "fc2/weights",
}


def record(stream, key, value):
    scope, name = key.encode().rsplit(b"/", 1)
    dtype = value.dtype.name.encode()
    stream.write(struct.pack("<5i", len(scope), len(name), len(dtype), value.ndim, value.nbytes))
    stream.write(scope + name + dtype + struct.pack(f"<{value.ndim}i", *value.shape))
    stream.write(memoryview(np.ascontiguousarray(value)).cast("B"))


def export(checkpoint, destination, encoder, int8=False):
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    embed = state["encoder.sequence_embed.weight"]
    if embed.shape != (64, 1536) or sum(k.endswith(".attn.q_ln.weight") for k in state) != 48:
        raise ValueError("expected ESM3 Small Open")
    params = {"embed/weights": embed}
    for i in range(48):
        for src, dst in BLOCK.items():
            x = state[f"transformer.blocks.{i}.{src}"]
            params[f"blocks/{i}/{dst}"] = x.T if x.ndim == 2 else x
    for name in ("structure_tokens", "ss8", "sasa", "residue"):
        params["tracks/" + name] = state[f"encoder.{name}_embed.weight"]
    params["tracks/function"] = torch.stack([state[f"encoder.function_embed.{i}.weight"] for i in range(8)])
    # The public CLI accepts binary coordinate validity and a fixed mean confidence of one.
    levels = torch.tensor([[0.0], [1.0]])
    basis = torch.exp(-((levels - torch.linspace(0, 1, 16)) * 16).square())
    for name in ("plddt", "structure_per_res_plddt"):
        prefix = f"encoder.{name}_projection."
        params["tracks/" + name] = torch.nn.functional.linear(
            basis, state[prefix + "weight"].float(), state[prefix + "bias"].float())
    for key, tensor in state.items():
        if key.startswith("transformer.blocks.0.geom_attn."):
            field = key.split("geom_attn.")[1].removesuffix(".weight")
            params["geom/" + field] = tensor.T if tensor.ndim == 2 else tensor
    params.update(encoder_params(encoder))
    write_bundle(params, destination, int8)


def encoder_params(checkpoint):
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if state["codebook.embeddings"].shape != (4096, 128) or state["pre_vq_proj.weight"].shape != (128, 1024):
        raise ValueError("expected ESM3 structure encoder v0")
    params = {}
    for name, value in state.items():
        if name.startswith("codebook.") and name != "codebook.embeddings":
            continue
        transpose = value.ndim == 2 and "embedding" not in name
        params["vq/" + name.replace(".", "/")] = value.T if transpose else value
    return params


def quantize(matrix):
    """Match colabfold-jax converters/quantise.py for ESM3's 128-row-aligned matrices."""
    x = matrix.float().numpy()
    norm = np.linalg.norm(x.astype(np.float64))
    for rows in (128, 64, 32, 16):
        blocks = x.reshape(-1, rows, x.shape[1])
        scale = np.abs(blocks).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        q = np.rint(blocks / scale[:, None, :]).clip(-127, 127).astype(np.int8)
        error = blocks - q * scale[:, None, :]
        if rows == 16 or np.linalg.norm(error.astype(np.float64)) <= 0.01 * norm:
            return q.reshape(x.shape), scale


def write_bundle(params, destination, int8):
    model = "esm3"
    filename = "esm3.int8.bin.zst" if int8 else "esm3.bin.zst"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        with compressed(bundle / filename) as stream:
            record(stream, "__meta__/__identifier__", np.frombuffer(model.encode().ljust(64, b"\0"), "u1"))
            record(stream, "__meta__/__convention__", np.array([4], "<i4"))
            for key, tensor in sorted(params.items()):
                if int8 and key.startswith("blocks/") and key.endswith("/weights"):
                    q, scale = quantize(tensor)
                    record(stream, key, q)
                    record(stream, key + "__q_scale", scale)
                elif tensor.dtype == torch.bfloat16:
                    record(stream, key, tensor.view(torch.uint16).numpy().astype("<u2", copy=False))
                else:
                    record(stream, key, tensor.float().numpy().astype("<f4", copy=False))
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--int8", action="store_true", help="quantize transformer projections only")
    args = parser.parse_args()
    export(args.checkpoint, args.destination, args.encoder, args.int8)
