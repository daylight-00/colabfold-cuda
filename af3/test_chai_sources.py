"""Check the Chai-1 A3M source tags with the CPU featuriser."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

EXE = Path(__file__).resolve().parents[1] / "cpp/featurise/af3-featurise"


def export(folder, header):
    msa = f">query\nACDE\n>{header}\nACDF\n"
    protein = dict(id="A", sequence="ACDE", unpairedMsa=msa, pairedMsa="", templates=[])
    job = dict(name="tags", dialect="alphafold3", version=4, modelSeeds=[7], sequences=[dict(protein=protein)])
    folder.mkdir()
    path = folder / "job.json"
    path.write_text(json.dumps(job))
    return subprocess.run([EXE, folder, "--no-weights", "--family=chai1", f"--job={path}", "--seed=7"],
                          capture_output=True, text=True)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        features = {}
        for source in ("uniref90", "bfd_uniclust", "mgnify", "uniprot", "legacy"):
            header = "hit" if source == "legacy" else f"source_database={source} hit"
            result = export(root / source, header)
            assert result.returncode == 0, result.stderr
            features[source] = (root / source / "model.bin").read_bytes()
        assert features["legacy"] == features["uniref90"]
        assert len(set(features.values())) == 4
        result = export(root / "bad", "source_database=unknown hit")
        assert result.returncode != 0 and "unknown Chai-1 A3M source_database" in result.stderr, result.stderr
