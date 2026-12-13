"""Pack local ESM checkpoint tensors into unquantized tower records."""
import argparse
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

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


def default_tracks(state):
    from esm.models.esm3 import ESM3
    from esm.pretrained import init_empty_weights

    with init_empty_weights():
        tokens = SimpleNamespace(sequence=SimpleNamespace(mask_token_id=32))
        model = ESM3(1536, 24, 256, 48, None, None, None, tokens)
    model.load_state_dict(state, strict=True, assign=True)
    model.float().cuda().eval()

    # Use the reference model's own default tracks, stopping at the tower input.
    class Encoded(Exception):
        pass

    def capture(module, inputs, output):
        raise Encoded(output.detach().float().cpu().numpy())

    model.encoder.register_forward_hook(capture)
    with torch.inference_mode():
        try:
            model(sequence_tokens=torch.arange(64, device="cuda")[None])
        except Encoded as result:
            return result.args[0].reshape(64, 1536)
    raise RuntimeError("ESM3 encoder hook was not called")


def read_esm2(checkpoint):
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(checkpoint)
    if checkpoint.name != "pytorch_model.bin.index.json":
        raise ValueError("expected a safetensors file or a PyTorch shard index")
    mapping = json.loads(checkpoint.read_text())["weight_map"]
    result = {}
    for name in sorted(set(mapping.values())):
        if Path(name).name != name or not name.endswith(".bin"):
            raise ValueError("invalid checkpoint shard name")
        # Keep tensors file-backed, especially on hosts smaller than a 15B checkpoint.
        shard = torch.load(checkpoint.parent / name, map_location="cpu", weights_only=True, mmap=True)
        expected = {key for key, src in mapping.items() if src == name}
        if set(shard) != expected:
            raise ValueError(f"shard keys disagree with index for {name}")
        result.update(shard)
    return result


def esm2_params(checkpoint):
    state = read_esm2(checkpoint)
    embed = state["esm.embeddings.word_embeddings.weight"]
    layers = sum(k.endswith(".attention.self.query.weight") for k in state)
    names = {(320, 6): "8m", (480, 12): "35m", (640, 30): "150m",
             (1280, 33): "650m", (2560, 36): "3b", (5120, 48): "15b"}
    width = embed.shape[1]
    if (width, layers) not in names or embed.shape[0] != 33:
        raise ValueError("expected a Hugging Face ESM2 checkpoint")
    params = {"esm2/embed/weights": embed}
    for suffix, leaf in [("weight", "scale"), ("bias", "offset")]:
        params[f"esm2/final_norm/{leaf}"] = state["esm.encoder.emb_layer_norm_after." + suffix]
    for i in range(layers):
        prefix = f"esm.encoder.layer.{i}."
        for src, dst in [("attention.LayerNorm", "attn_norm"), ("LayerNorm", "ffn_norm"),
                         ("attention.output.dense", "attn_out"), ("intermediate.dense", "fc1"),
                         ("output.dense", "fc2")]:
            w = state[prefix + src + ".weight"]
            b = state[prefix + src + ".bias"]
            key = f"esm2/blocks/{dst}/{i}/"
            if dst.endswith("_norm"):
                params[key + "scale"], params[key + "offset"] = w, b
            else:
                params[key + "weights"], params[key + "bias"] = w.T, b
        for suffix, leaf in [("weight", "weights"), ("bias", "bias")]:
            parts = [state[prefix + f"attention.self.{name}.{suffix}"] for name in ("query", "key", "value")]
            # Delay concatenation until serialization to bound peak memory.
            params[f"esm2/blocks/qkv/{i}/{leaf}"] = parts
    return "esm2-" + names[width, layers], params


def tower_params(checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    esm3 = "encoder.sequence_embed.weight" in state
    embed = state["encoder.sequence_embed.weight" if esm3 else "embed.weight"]
    layers = sum(k.endswith(".attn.q_ln.weight") for k in state)
    models = {(False, 960, 30): "300m", (False, 1152, 36): "600m", (True, 1536, 48): "esm3"}
    model = models.get((esm3, embed.shape[1], layers))
    if not model:
        raise ValueError("unsupported checkpoint architecture")
    params = {"embed/weights": embed, "final_norm/scale": state["transformer.norm.weight"]}
    for i in range(layers):
        for src, dst in BLOCK.items():
            x = state[f"transformer.blocks.{i}.{src}"]
            params[f"blocks/{i}/{dst}"] = x.T if x.ndim == 2 else x
    return model, params, state


def esmc6_params(index):
    """Read Biohub's split-projection safetensors, keeping shard storage file-backed."""
    from safetensors import safe_open

    mapping = json.loads(index.read_text())["weight_map"]
    state = {}
    for filename in sorted(set(mapping.values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("invalid ESM-C shard name")
        with safe_open(index.parent / filename, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != {k for k, name in mapping.items() if name == filename}:
                raise ValueError(f"shard keys disagree with index for {filename}")
            for k in shard.keys():
                if k.startswith("esmc."):
                    state[k] = shard.get_tensor(k)

    def take(key, *shape):
        value = state.pop("esmc." + key, None)
        if value is None or value.shape != shape or value.dtype != torch.float32:
            raise ValueError(f"expected split FP32 ESM-C 6B tensor {key} of shape {shape}")
        return value

    d, f = 2560, 6912
    params = {"embed/weights": take("embed_tokens.weight", 64, d),
              "final_norm/scale": take("norm.weight", d)}
    for i in range(80):
        src = f"layers.{i}."
        dst = f"blocks/{i}/"
        for suffix, leaf in (("weight", "scale"), ("bias", "offset")):
            params[dst+"attn_norm/"+leaf] = take(src+"input_layernorm."+suffix, d)
            params[dst+"ffn_norm/"+leaf] = take(src+"post_attention_layernorm."+suffix, d)
        attn = src+"self_attn."
        for qk in ("q", "k"):
            params[dst+qk+"_norm/scale"] = take(attn+qk+"_norm.weight", d)
        # The writer concatenates rows and transposes one projection at a time.
        params[dst+"qkv/weights"] = [take(attn+k+"_proj.weight", d, d) for k in ("q", "k", "v")]
        params[dst+"attn_out/weights"] = take(attn+"o_proj.weight", d, d).T
        params[dst+"fc1/weights"] = [take(src+"mlp."+k+"_proj.weight", f, d) for k in ("gate", "up")]
        params[dst+"fc2/weights"] = take(src+"mlp.down_proj.weight", d, f).T
    if state:
        raise ValueError(f"unexpected ESM-C tensor {next(iter(state))}")
    return params


def convert(checkpoint, destination):
    if checkpoint.name == "model.safetensors.index.json":
        model, params = "6b", esmc6_params(checkpoint)
    elif checkpoint.suffix == ".safetensors" or checkpoint.name == "pytorch_model.bin.index.json":
        model, params = esm2_params(checkpoint)
    else:
        model, params, state = tower_params(checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        if model == "esm3":
            default_tracks(state).astype("<f4").tofile(bundle / "token_table.f32")
        with compressed(bundle / f"{model}.bin.zst") as stream:
            record(stream, "__meta__/__identifier__", np.frombuffer(model.encode().ljust(64, b"\0"), "u1"))
            record(stream, "__meta__/__convention__", np.array([4], "<i4"))
            for key, tensor in sorted(params.items()):
                if isinstance(tensor, list):
                    tensor = torch.cat(tensor)
                    if tensor.ndim == 2:
                        tensor = tensor.T
                record(stream, key, tensor.float().numpy().astype("<f4", copy=False))
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.checkpoint, args.destination)
