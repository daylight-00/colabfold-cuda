"""Offline FP32 CUDA vs ESM3 SDK regression on text tracks and optional PDB."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def compare(reference, actual):
    fields = {p.name for p in reference.glob("*.npy")}
    if len(fields) < 7 or fields != {p.name for p in actual.glob("*.npy")}:
        raise AssertionError("incomplete ESM3 outputs")
    for name in sorted(fields):
        a, b = np.load(reference / name), np.load(actual / name)
        if a.shape != b.shape or b.dtype != np.float32:
            raise AssertionError(name)
        err = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)
        print(reference.name, name, "relative L2", err, flush=True)
        if not err < 1e-4:
            raise AssertionError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--pdb", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--decoder", type=Path)
    args = parser.parse_args()
    if (args.encoder or args.decoder) and not args.pdb:
        parser.error("--encoder and --decoder require a PDB fixture")
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "fixtures/bioemu2/6mrr.json").read_text())
    seq = fixture["sequences"][0]["protein"]["sequence"]
    sdk = ["--snapshot", args.snapshot.resolve()]
    cuda = ["--native-bundle", args.bundle.resolve()]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)

        def run(action, src, out, flags):
            subprocess.run([sys.executable, root / "cf-esm3", action, src, out, *flags],
                           cwd=work, check=True)

        text = dict(sequence=seq, secondary_structure=("GHITEBSC_" * len(seq))[:len(seq)],
                    sasa=([None, 0.8, 4, 15, 40, 92, 152] * len(seq))[:len(seq)])
        (work / "text.json").write_text(json.dumps(text))
        for name, backend in [("sdk", sdk), ("native", cuda)]:
            run("forward", "text.json", name, [*backend, "--attentions"])
        compare(work / "sdk", work / "native")
        if args.pdb:
            run("encode", args.pdb.absolute(), "encoded", sdk)
            with np.load(work / "encoded/tokens.npz") as data:
                tracks = dict(data)
            if args.encoder:
                run("encode", args.pdb.absolute(), "native-encoded",
                    ["--native-bundle", args.encoder.resolve()])
                with np.load(work / "native-encoded/tokens.npz") as native:
                    if set(native.files) != set(tracks):
                        raise AssertionError("structure encoder track set")
                    for field, expected in tracks.items():
                        np.testing.assert_array_equal(native[field], expected)
                    print("structure ids match", len(native["structure"]) - 2)
            if args.decoder:
                source = "native-encoded" if args.encoder else "encoded"
                run("decode", "encoded/tokens.npz", "sdk-decoded", [*sdk, "--precision", "fp32"])
                run("decode", source + "/tokens.npz", "cuda-decoded",
                    ["--native-bundle", args.decoder.resolve()])
                a, b = [json.loads((work / name / "protein.json").read_text())
                        for name in ("sdk-decoded", "cuda-decoded")]
                if a["sequence"] != b["sequence"]:
                    raise AssertionError("decoded sequence")
                for field in ("coordinates", "plddt", "ptm", "pae"):
                    x, y = np.asarray(a[field], float), np.asarray(b[field], float)
                    np.testing.assert_allclose(x, y, rtol=0, atol=1e-4, equal_nan=True)
                    print(field, "maximum absolute error", np.nanmax(np.abs(x-y)), flush=True)
            n = len(tracks["sequence"])
            # Exercise both optional embedding tables and repeated padding.
            tracks["function"] = np.arange(n * 8).reshape(n, 8) % 260
            tracks["residue_annotations"] = np.zeros((n, 16), np.int64)
            tracks["residue_annotations"][1:-1, :2] = (1, 1477)
            np.savez(work / "tracks.npz", **tracks)
            for name, backend in [("sdk-pdb", sdk), ("native-pdb", cuda)]:
                run("forward", "tracks.npz", name, backend)
            compare(work / "sdk-pdb", work / "native-pdb")


if __name__ == "__main__":
    main()
