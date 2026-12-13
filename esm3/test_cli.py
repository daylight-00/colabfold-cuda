"""Offline ESM3 SDK round trip and full forward smoke test."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def main(snapshot):
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "fixtures/bioemu2/6mrr.json").read_text())
    seq = fixture["sequences"][0]["protein"]["sequence"]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "protein.json").write_text(json.dumps({"sequence": seq}))
        for action in ("encode", "forward", "decode"):
            source = "protein.json" if action == "encode" else "encode/tokens.npz"
            subprocess.run([sys.executable, root / "cf-esm3", action, source, action,
                            "--snapshot", snapshot], check=True, cwd=work)
        decoded = json.loads((work / "decode/protein.json").read_text())
        if decoded["sequence"] != seq:
            raise AssertionError("sequence changed on round trip")
        for track in ("sequence", "structure", "secondary_structure", "sasa", "function", "residue"):
            x = np.load(work / "forward" / f"{track}_logits.npy")
            if x.shape[:2] != (1, len(seq) + 2) or not np.isfinite(x).all():
                raise AssertionError(track)
        x = np.load(work / "forward/embeddings.npy")
        if x.shape != (1, len(seq) + 2, 1536) or not np.isfinite(x).all():
            raise AssertionError("embeddings")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
