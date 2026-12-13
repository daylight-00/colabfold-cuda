#!/usr/bin/env python3
"""Run the local ESM3 Small Open model with the upstream esm SDK."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["forward", "encode", "decode", "generate", "function-logits"])
    parser.add_argument("input", type=Path, help="protein JSON, PDB, or encoded NPZ")
    parser.add_argument("output", type=Path, help="new output directory")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--snapshot", type=Path, help="SDK root containing data/weights")
    backend.add_argument("--native-bundle", type=Path, help="CUDA weights for encode, forward, decode or function-logits")
    parser.add_argument("--precision", choices=("fp32", "tf32"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attentions", action="store_true")
    parser.add_argument("--config", type=Path, help="SDK GenerationConfig JSON")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    if (args.action == "generate") != bool(args.config):
        parser.error("--config is required exclusively for generate")
    if args.attentions and args.action != "forward":
        parser.error("--attentions requires forward")
    if args.action == "decode" and args.input.suffix != ".npz":
        parser.error("decode requires encoded NPZ")
    if args.action == "function-logits":
        if not args.native_bundle or args.precision == "tf32" or args.device != "cuda" or args.input.suffix != ".npz":
            parser.error("function-logits requires native CUDA FP32 and token NPZ")
        from native import function_logits
        function_logits(args.input, args.output, args.native_bundle)
        return
    if args.native_bundle:
        if args.action == "decode":
            if args.precision == "tf32" or args.device != "cuda":
                parser.error("native decode requires CUDA FP32")
            from native import decode
            decode(args.input, args.output, args.native_bundle)
            return
        if args.action == "encode":
            if args.input.suffix.lower() not in (".json", ".pdb") or args.precision == "tf32" or args.device != "cuda":
                parser.error("native encode requires JSON or PDB and CUDA FP32")
            from native import encode
            encode(args.input, args.output, args.native_bundle)
            return
        if args.action != "forward" or args.input.suffix not in (".npz", ".json") or args.device != "cuda":
            parser.error("native forward requires JSON or encoded NPZ and cuda")
        from native import forward
        forward(args.input, args.output, args.native_bundle, args.precision or "fp32", args.attentions)
        return
    if args.precision == "tf32":
        parser.error("--precision tf32 requires --native-bundle")
    root = args.snapshot.resolve()
    if not (root / "data/weights/esm3_sm_open_v1.pth").is_file():
        parser.error("missing ESM3 Small Open weights")
    import attrs
    import numpy as np
    import torch
    from esm import pretrained
    from esm.sdk.api import ESMProtein, ESMProteinTensor, GenerationConfig
    from esm.utils.types import FunctionAnnotation

    # Resolve all lazy SDK codecs from the same local snapshot in this process.
    from esm.utils.constants import esm3 as constants
    constants.data_root = pretrained.data_root = lambda model: root
    torch.manual_seed(args.seed)
    model = pretrained.ESM3_sm_open_v0("cpu").float().to(args.device).eval()
    fields = dict(sequence="sequence_tokens", structure="structure_tokens",
                  secondary_structure="ss8_tokens", sasa="sasa_tokens",
                  function="function_tokens", residue_annotations="residue_annotation_tokens",
                  coordinates="structure_coords")
    with torch.inference_mode():
        if args.input.suffix == ".npz":
            with np.load(args.input, allow_pickle=False) as data:
                if not data.files or set(data.files) - fields.keys():
                    parser.error("expected unbatched SDK token tracks from encode")
                tokens = ESMProteinTensor(**{k: torch.from_numpy(v).to(args.device)
                                             for k, v in data.items()})
        else:
            if args.input.suffix.lower() == ".pdb":
                protein = ESMProtein.from_pdb(str(args.input))
            else:
                payload = json.loads(args.input.read_text())
                if payload.get("coordinates") is not None:
                    payload["coordinates"] = torch.tensor(payload["coordinates"], dtype=torch.float32)
                if payload.get("function_annotations") is not None:
                    payload["function_annotations"] = [FunctionAnnotation(**a) for a in payload["function_annotations"]]
                protein = ESMProtein(**payload)
            tokens = model.encode(protein)
        tracks = {k: getattr(tokens, k) for k in fields if getattr(tokens, k) is not None}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            dest = Path(tmp) / "result"
            dest.mkdir()
            if args.action == "forward":
                inputs = {fields[k]: v.unsqueeze(0) for k, v in tracks.items()}
                if "coordinates" in tracks:
                    inputs["per_res_plddt"] = inputs["structure_coords"].isfinite().all(-1).any(-1).float()
                result = model(**inputs, output_attentions=args.attentions)
                for name, value in vars(result).items():
                    if value is None:
                        continue
                    if isinstance(value, (tuple, list)):
                        value = torch.stack(value)
                    np.save(dest / (name + ".npy"), value.float().cpu().numpy())
            elif args.action == "encode":
                np.savez(dest / "tokens.npz", **{k: v.cpu().numpy() for k, v in tracks.items()})
            else:
                if args.action == "generate":
                    config = GenerationConfig(**json.loads(args.config.read_text()))
                    tokens = model.generate(tokens, config)
                    if not isinstance(tokens, ESMProteinTensor):
                        raise RuntimeError(str(tokens))
                # The SDK constructs its decoder lazily in the checkpoint dtype (BF16).
                if args.precision == "fp32" and tokens.structure is not None:
                    model.get_structure_decoder().float()
                decoded = model.decode(tokens)
                if decoded.coordinates is not None:
                    decoded.to_pdb(str(dest / "structure.pdb"))
                def serialize(x):
                    if attrs.has(type(x)):
                        return attrs.asdict(x, recurse=False)
                    if isinstance(x, torch.Tensor):
                        array = x.cpu().numpy()
                        if not np.isfinite(array).all():
                            return np.where(np.isfinite(array), array, None).tolist()
                        return array.tolist()
                    return vars(x)
                (dest / "protein.json").write_text(json.dumps(decoded, default=serialize, allow_nan=False))
            dest.rename(args.output)


if __name__ == "__main__":
    main()
