"""Export the complete ESM3 Small Open forward weights without instantiating the SDK."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plm"))
from convert import BLOCK, compressed, record, tower_params


def export(checkpoint, destination, encoder=None, storage=None):
    if destination.exists():
        raise FileExistsError(destination)
    name, params, state = tower_params(checkpoint)
    if name != "esm3":
        raise ValueError("expected ESM3 Small Open")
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
        if encoder is None and key.startswith("output_heads."):
            _, head, layer, field = key.split(".")
            params[f"heads/{head}/{layer}/{field}"] = tensor.T if tensor.ndim == 2 else tensor
    if encoder is not None:
        params.update(encoder_params(encoder))
        # Embeddings are returned before the output heads' normalization.
        del params["final_norm/scale"]
    model = "esm3-embeddings" if encoder else "esm3-forward"
    write_bundle(params, destination, model, storage)


def export_encoder(checkpoint, destination):
    if destination.exists():
        raise FileExistsError(destination)
    write_bundle(encoder_params(checkpoint), destination, "esm3-encoder")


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


def export_decoder(checkpoint, destination):
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if state["embed.weight"].shape != (4101, 1280):
        raise ValueError("expected ESM3 structure decoder v0")
    params = {"embed/weights": state["embed.weight"],
              "final_norm/scale": state["decoder_stack.norm.weight"]}
    for i in range(30):
        for src, dst in BLOCK.items():
            value = state[f"decoder_stack.blocks.{i}.{src}"]
            params[f"blocks/{i}/{dst}"] = value.T if value.ndim == 2 else value
    for name, value in state.items():
        if name.startswith(("affine_output_projection.", "plddt_head.", "pairwise_classification_head.")):
            # The last 64 bins are the aligned error distribution used in decode.
            if name == "pairwise_classification_head.linear2.weight":
                value = value[-64:]
            params["decode/" + name.replace(".", "/")] = value.T if value.ndim == 2 else value
    write_bundle(params, destination, "esm3-decoder")


def export_function(checkpoint, destination):
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if state["embedding.weight"].shape != (128, 1024):
        raise ValueError("expected ESM3 function decoder v0")
    # This decoder uses a biased, GELU transformer with no Q/K normalization.
    # Reuse the variable-width dense attention implementation in esm2.cuh.
    params = {"esm2/embed/weights": state["embedding.weight"],
              "esm2/final_norm/scale": state["decoder.norm.weight"],
              "esm2/final_norm/offset": torch.zeros(1024)}
    for i in range(3):
        for name, key in [("attn.layernorm_qkv.0", "attn_norm"), ("attn.layernorm_qkv.1", "qkv"),
                          ("attn.out_proj", "attn_out"), ("ffn.0", "ffn_norm"),
                          ("ffn.1", "fc1"), ("ffn.3", "fc2")]:
            src = f"decoder.blocks.{i}.{name}"
            dst = f"esm2/blocks/{key}/{i}"
            if key.endswith("_norm"):
                params[dst + "/scale"] = state[src + ".weight"]
                params[dst + "/offset"] = state[src + ".bias"]
            else:
                params[dst + "/weights"] = state[src + ".weight"].T
                params[dst + "/bias"] = state[src + ".bias"]
    for name, value in state.items():
        if name.startswith("heads."):
            params[name.replace(".", "/")] = value.T if value.ndim == 2 else value
    write_bundle(params, destination, "esm3-function")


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


def write_bundle(params, destination, model, storage=None):
    if storage:
        model = "esm3"
    filename = "esm3.int8.bin.zst" if storage == "int8" else f"{model}.bin.zst"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        with compressed(bundle / filename) as stream:
            record(stream, "__meta__/__identifier__", np.frombuffer(model.encode().ljust(64, b"\0"), "u1"))
            record(stream, "__meta__/__convention__", np.array([4], "<i4"))
            for key, tensor in sorted(params.items()):
                if storage == "int8" and key.startswith("blocks/") and key.endswith("/weights"):
                    q, scale = quantize(tensor)
                    record(stream, key, q)
                    record(stream, key + "__q_scale", scale)
                elif storage and tensor.dtype == torch.bfloat16:
                    record(stream, key, tensor.view(torch.uint16).numpy().astype("<u2", copy=False))
                else:
                    record(stream, key, tensor.float().numpy().astype("<f4", copy=False))
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--embeddings-only", type=Path, metavar="ENCODER", help="pack the backbone and structure encoder only")
    mode.add_argument("--structure-encoder", action="store_true")
    mode.add_argument("--structure-decoder", action="store_true")
    mode.add_argument("--function-decoder", action="store_true")
    parser.add_argument("--storage", choices=("native", "int8"),
                        help="embedding bundle storage (default: legacy FP32)")
    args = parser.parse_args()
    if args.storage and not args.embeddings_only:
        parser.error("--storage requires --embeddings-only")
    convert = export
    if args.structure_encoder:
        convert = export_encoder
    elif args.structure_decoder:
        convert = export_decoder
    elif args.function_decoder:
        convert = export_function
    if args.embeddings_only:
        export(args.checkpoint, args.destination, args.embeddings_only, args.storage)
    else:
        convert(args.checkpoint, args.destination)
