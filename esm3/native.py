"""Prepare one SDK token sample for the CUDA forward pass. No Torch dependency."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


RESIDUES = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
                        "ARNDCQEGHILKMFPSTWYV", strict=True))
SASA_EDGES = np.array([.8, 4, 9.6, 16.4, 24.5, 32.9, 42, 51.5, 61.2,
                          70.9, 81.6, 93.3, 107.2, 125.4, 151.4], dtype=np.float32)
SEQUENCE = "LAGVSERTIDPKQNFYMHWCXBUZO.-|_"


def rotation(x, y):
    def unit(v):
        return v / np.sqrt((v*v).sum(-1, keepdims=True) + 1e-10)

    x = unit(x)
    y = unit(y - (x*y).sum(-1, keepdims=True)*x)
    return np.stack([x, y, np.cross(x, y)], -1)


def pack(data):
    widths = {"sequence": 1, "structure": 1, "secondary_structure": 1, "sasa": 1,
              "function": 8, "residue_annotations": 16}
    vocab = {"sequence": 64, "structure": 4101, "secondary_structure": 11, "sasa": 19,
             "function": 260, "residue_annotations": 1478}
    if not data or set(data) - widths.keys() - {"coordinates"}:
        raise ValueError("expected SDK token tracks")
    n = len(next(iter(data.values())))
    if not 1 <= n <= 65536:
        raise ValueError("invalid token count")
    tracks = np.zeros((n, 30), "<i4")
    tracks[:, 0] = 32
    tracks[:, 1] = 4096
    start = 0
    for name, width in widths.items():
        if name in data:
            t = data[name]
            shape = (n,) if width == 1 else (n, width)
            lower = -1 if name == "structure" else 0
            if t.shape != shape or t.dtype.kind not in "iu" or int(t.min()) < lower or int(t.max()) >= vocab[name]:
                raise ValueError(f"invalid {name} tokens")
            tracks[:, start:start + width] = t.reshape(n, width)
        start += width
    structure = tracks[:, 1]
    structure[structure == -1] = 4096
    for token, code in [(0, 4098), (1, 4099), (2, 4097), (31, 4100)]:
        structure[tracks[:, 0] == token] = code

    frames = np.zeros((n, 12), "<f4")
    if "coordinates" in data:
        xyz = data["coordinates"].astype(np.float32)
        if xyz.ndim != 3 or xyz.shape[0] != n or xyz.shape[1] < 3 or xyz.shape[2] != 3:
            raise ValueError("expected unbatched coordinates [tokens, atoms, 3]")
        tracks[:, 28] = np.isfinite(xyz).all(-1).any(-1)
        xyz = xyz[:, :3]
        valid = (np.isfinite(xyz) & (xyz < 1e6)).all(axis=(1, 2))
        tracks[:, 29] = valid
        nitrogen, ca, carbon = xyz[valid].transpose(1, 0, 2)
        frames[valid, :9] = rotation(ca - carbon, nitrogen - ca).reshape(-1, 9)
        frames[valid, 9:] = ca
    return np.concatenate([tracks, frames.view("<i4")], axis=1)


def tokenize(payload):
    """Encode the text tracks of one SDK-style JSON object."""
    data = {}
    extra = [k for k, v in payload.items() if v is not None
             and k not in {"sequence", "secondary_structure", "sasa"}]
    if extra:
        raise ValueError(f"encode {extra} with the SDK and pass tokens.npz")
    for field, alphabet, first, last in [
        ("sequence", SEQUENCE, 0, 2),
        ("secondary_structure", "_GHITEBSC", 0, 0)
    ]:
        text = payload.get(field)
        if text is not None:
            if not isinstance(text, str) or not text:
                raise ValueError(f"empty or invalid {field}")
            # The SDK maps missing secondary structure and SASA to PAD (0).
            offset = 4 if field == "sequence" else 2
            ids = {c: i for i, c in enumerate(alphabet, offset)}
            if field == "secondary_structure":
                ids["_"] = 0
            text = text.replace("<mask>" if field == "sequence" else "<pad>", "_")
            if set(text) - ids.keys():
                raise ValueError(f"unsupported character in {field}")
            data[field] = np.array([first, *map(ids.__getitem__, text), last])
    if payload.get("sasa") is not None:
        tokens = [0]
        for value in payload["sasa"]:
            if value is None or value == "<pad>":
                tokens.append(0)
            elif value == "<unk>":
                tokens.append(2)
            elif isinstance(value, (int, float)) and np.isfinite(value):
                tokens.append(3 + SASA_EDGES.searchsorted(np.float32(value)))
            else:
                raise ValueError("invalid SASA value")
        data["sasa"] = np.array(tokens + [0])
    return data


def forward(path, destination, bundle, precision, attentions=False):
    exe = Path(__file__).resolve().parents[1] / "cf-plm"
    if path.suffix == ".json":
        rows = pack(tokenize(json.loads(path.read_text())))
    else:
        with np.load(path, allow_pickle=False) as data:
            rows = pack(dict(data))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        source = Path(tmp) / "rows.bin"
        rows.tofile(source)
        out = Path(tmp) / "states"
        cmd = [exe, "esm3-forward", bundle, precision, source, out]
        subprocess.run(cmd + (["--attentions"] if attentions else []), check=True)
        if attentions:
            raw = out / "attention.f32"
            shape = (48, 1, 24, len(rows), len(rows))
            wrap_float_file(raw, out / "attentions.npy", shape)
        out.rename(destination)


def protein_from_pdb(path):
    """Read the first PDB model and first alternate location for standard ATOM residues."""
    atoms = ("N CA C CB O CG CG1 CG2 OG OG1 SG CD CD1 CD2 ND1 ND2 OD1 OD2 SD CE CE1 "
             "CE2 CE3 NE NE1 NE2 OE1 OE2 CH2 NH1 NH2 OH CZ CZ2 CZ3 NZ OXT").split()
    seq, xyz = [], []
    prev = None
    alt = ""
    with path.open() as stream:
        for line in stream:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  "):
                continue
            key = line[21:27]
            if key != prev:
                if prev is not None and prev[0] != key[0]:
                    seq.append("|")
                    xyz.append(np.full((37, 3), np.nan, np.float32))
                code = line[17:20].strip()
                if code not in RESIDUES:
                    raise ValueError(f"nonstandard ATOM residue {code}, use SDK encode")
                seq.append(RESIDUES[code])
                xyz.append(np.full((37, 3), np.nan, np.float32))
                prev, alt = key, ""
            if line[16] != " ":
                alt = alt or line[16]
                if alt != line[16]:
                    continue
            atom = line[12:16].strip()
            if atom in atoms:
                xyz[-1][atoms.index(atom)] = [float(line[i:i+8]) for i in (30, 38, 46)]
    if not seq:
        raise ValueError("no ATOM records")
    return {"sequence": "".join(seq), "coordinates": np.stack(xyz)}


def neighborhoods(rows):
    """Yield small blocks of 16 nearest frames in the structure encoder layout."""
    frames = rows[:, 30:].view("<f4")
    ca = frames[:, 9:]
    n = len(ca)
    valid = rows[:, 29].astype(bool)
    k = min(n, 16)
    for start in range(0, n, 128):
        indices = np.arange(start, min(start + 128, n))
        diff = ca[indices, None] - ca[None]
        d2 = np.sum(diff*diff, axis=-1)
        missing = ~(valid[indices, None] & valid[None, :])
        d2[missing] = np.inf
        nearest = np.argsort(d2, axis=-1, kind="stable")[:, :k]
        # Invalid keys are masked out. Keep the query itself first even if frameless.
        nearest[~valid[indices], 0] = indices[~valid[indices]]
        group = rows[nearest]
        group[:, :, 0] = np.clip(nearest - nearest[:, :1], -32, 32) + 33
        yield group


def encode(path, destination, bundle):
    """Encode an SDK-style JSON object or standard PDB as a reusable token NPZ."""
    data = protein_from_pdb(path) if path.suffix.lower() == ".pdb" else json.loads(path.read_text())
    coordinates = data.pop("coordinates", None)
    tracks = tokenize(data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "encoded"
        out.mkdir()
        if coordinates is not None:
            xyz = np.asarray(coordinates, dtype="<f4")
            if xyz.ndim != 3 or xyz.shape[1:] != (37, 3) or not len(xyz):
                raise ValueError("expected atom37 coordinates without special tokens")
            tracks["coordinates"] = np.pad(xyz, ((1, 1), (0, 0), (0, 0)), constant_values=np.inf)
            rows = pack(tracks)[1:-1]
            source = Path(tmp) / "neighbors.bin"
            with source.open("wb") as stream:
                np.array([len(rows)], dtype="<i4").tofile(stream)
                for group in neighborhoods(rows):
                    group.tofile(stream)
            codes = Path(tmp) / "codes.bin"
            exe = Path(__file__).resolve().parents[1] / "cf-plm"
            subprocess.run([exe, "esm3-encode", bundle, "fp32", source, codes], check=True)
            tracks["structure"] = np.r_[4098, np.fromfile(codes, dtype="<i4"), 4097].astype(np.int64)
        pack(tracks)
        np.savez(out / "tokens.npz", **tracks)
        out.rename(destination)


def backbone(affine):
    """Transform the three reference backbone atoms and infer carbonyl oxygen."""
    trans = affine[:, :3] * 10
    axes = affine[:, 3:9].reshape(-1, 2, 3)
    axes = axes / (np.linalg.norm(axes, axis=-1, keepdims=True) + 1e-5)
    x, y = (trans[:, None] + axes).transpose(1, 0, 2)
    rot = rotation(trans - x, y - trans)
    template = np.array([[.5256, 1.3612, 0], [0, 0, 0], [-1.5251, 0, 0]], np.float32)
    xyz = np.full((len(trans), 37, 3), np.nan, dtype=np.float32)
    xyz[:, :3] = template @ rot.transpose(0, 2, 1) + trans[:, None]
    n, ca, c = xyz[:, :3].transpose(1, 0, 2)
    frame = rotation(c[:-1] - ca[:-1], n[1:] - c[:-1])
    xyz[:-1, 4] = c[:-1] + frame @ np.array([.624, -1.0613, .0103], np.float32)
    return xyz


def write_pdb(path, sequence, xyz, confidence):
    names = {v: k for k, v in RESIDUES.items()}
    chains = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chain, number, serial = 0, 0, 0
    with path.open("w") as stream:
        for i, code in enumerate(sequence):
            if code == "|":
                chain += 1
                number = 0
                stream.write("TER\n")
                continue
            number += 1
            if chain >= len(chains) or number > 9999:
                raise ValueError("structure exceeds PDB chain or residue field")
            for atom, j in [("N", 0), ("CA", 1), ("C", 2), ("O", 4)]:
                if not np.isfinite(xyz[i, j]).all():
                    continue
                serial += 1
                x, y, z = xyz[i, j]
                stream.write(f"ATOM  {serial:5} {(' '+atom):4} {names.get(code, 'UNK')} "
                             f"{chains[chain]}{number:4}    {x:8.3f}{y:8.3f}{z:8.3f}"
                             f"{1.:6.2f}{100*confidence[i]:6.2f}          {atom[0]:>2}  \n")
        stream.write("END\n")


def decode(path, destination, bundle):
    """Decode discrete text tracks and unmasked structure tokens."""
    with np.load(path, allow_pickle=False) as data:
        tracks = dict(data)
    pack(tracks)
    if any(k in tracks and tracks[k].any() for k in ("function", "residue_annotations")):
        raise ValueError("use SDK decode for function or residue annotations")
    result = dict(sequence=None, secondary_structure=None, sasa=None, coordinates=None,
                  plddt=None, ptm=None, pae=None, function_annotations=None)
    if "sequence" in tracks:
        seq = tracks["sequence"][1:-1]
        if np.any((seq < 4) | (seq > 32)):
            raise ValueError("unexpected sequence token")
        result["sequence"] = "".join(SEQUENCE[i-4] for i in seq)
    if "secondary_structure" in tracks:
        alphabet = ["_", "<motif>", "<unk>", *"GHITEBSC"]
        result["secondary_structure"] = "".join(alphabet[i] for i in tracks["secondary_structure"][1:-1])
    if "sasa" in tracks:
        boundaries = np.r_[np.float32(0), SASA_EDGES, 2*SASA_EDGES[-1]]
        alphabet = [None, "<motif>", "<unk>", *((boundaries[1:] + boundaries[:-1])/2).tolist()]
        result["sasa"] = [alphabet[i] for i in tracks["sasa"][1:-1]]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        tmp = Path(tmp)
        out = tmp / "decoded"
        out.mkdir()
        if "structure" in tracks:
            codes = tracks["structure"]
            if np.any(codes == 4096):
                raise ValueError("native structure decoding requires unmasked tokens")
            codes.astype("<i4").tofile(tmp / "ids")
            exe = Path(__file__).resolve().parents[1] / "cf-plm"
            subprocess.run([exe, "esm3-decode", bundle, "fp32", tmp / "ids", tmp], check=True)
            xyz = backbone(np.load(tmp / "affine.npy")[1:-1])
            logits = np.load(tmp / "confidence.npy")[1:-1]
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights = (np.arange(50, dtype=np.float32) + .5)/50
            conf = (probs @ weights) / probs.sum(axis=1)
            sequence = result["sequence"] or "X"*len(xyz)
            write_pdb(out / "structure.pdb", sequence, xyz, conf)
            result.update(coordinates=np.where(np.isfinite(xyz), xyz, None).tolist(), plddt=conf.tolist(),
                          ptm=np.load(tmp / "ptm.npy").tolist(), pae=np.load(tmp / "pae.npy").tolist())
        elif "coordinates" in tracks:
            xyz = tracks["coordinates"][1:-1]
            result["coordinates"] = np.where(np.isfinite(xyz), xyz, None).tolist()
        (out / "protein.json").write_text(json.dumps(result, allow_nan=False))
        out.rename(destination)

def wrap_float_file(raw, destination, shape):
    if raw.stat().st_size != 4 * np.prod(shape):
        raise ValueError(f"incomplete output {raw.name}")
    with destination.open("wb") as f, raw.open("rb") as src:
        np.lib.format.write_array_header_1_0(f, dict(descr="<f4", fortran_order=False, shape=shape))
        shutil.copyfileobj(src, f)
    raw.unlink()


def function_logits(path, destination, bundle):
    """Evaluate the numeric function decoder, including special-token rows."""
    with np.load(path, allow_pickle=False) as data:
        ids = data["function"]
    if (ids.ndim != 2 or ids.shape[1] != 8 or ids.dtype.kind not in "iu" or not len(ids)
            or ids.min() < 0 or ids.max() >= 260):
        raise ValueError("expected integer function ids with shape [N,8] and values 0..259")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        tmp = Path(tmp)
        out = tmp / "scores"
        ids.astype("<i4").tofile(tmp / "tokens")
        exe = Path(__file__).resolve().parents[1] / "cf-plm"
        subprocess.run([exe, "esm3-function", bundle, "fp32", tmp / "tokens", out], check=True)
        for key, width in [("interpro_logits", 29026), ("keyword_logits", 58641), ("keyword_tfidf", 58641)]:
            wrap_float_file(out / (key + ".f32"), out / (key + ".npy"), (len(ids), width))
        out.rename(destination)
