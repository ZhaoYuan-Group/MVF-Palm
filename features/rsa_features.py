import math
from pathlib import Path

import pandas as pd

RSA_VERSION = "rsa_tien2013_clipped_v1"
MAX_ASA = dict(zip(
    "ARNDCQEGHILKMFPSTWYV",
    (129, 274, 195, 193, 167, 225, 223, 104, 224, 197, 201, 236, 224, 240, 159, 155, 172, 285, 263, 174),
))
THREE_TO_ONE = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))


def acc_to_rsa(value, residue, dssp=False):
    amino = str(residue).strip()
    if dssp and len(amino) == 1 and amino.islower():
        amino = "C"
    amino = THREE_TO_ONE.get(amino.upper(), amino.upper())
    if amino not in MAX_ASA:
        raise ValueError(f"No RSA reference area for residue {residue!r}")
    area = float(value)
    if not math.isfinite(area) or area < 0:
        raise ValueError(f"Invalid absolute accessibility: {value!r}")
    return min(area / MAX_ASA[amino], 1.0)


def require_rsa(frame):
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    if "rsa" not in frame:
        raise ValueError("RSA column required; convert legacy ACC files with scripts/convert_structure_rsa.py")
    values = pd.to_numeric(frame["rsa"], errors="raise")
    if not values.map(lambda x: math.isfinite(x) and 0 <= x <= 1).all():
        raise ValueError("RSA must contain finite fractions in [0, 1], not percentages or absolute areas")
    frame["rsa"] = values
    return frame


def convert_frame(frame):
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    if "rsa" not in frame:
        area = next((c for c in ("acc", "asa", "accessibility") if c in frame), None)
        amino = next((c for c in ("resname", "aa", "amino_acid", "residue_name") if c in frame), None)
        if area is None or amino is None:
            raise ValueError("ACC conversion requires an area column and resname/aa/amino_acid/residue_name")
        frame["rsa"] = [acc_to_rsa(a, r) for a, r in zip(frame[area], frame[amino])]
    frame = require_rsa(frame)
    return frame.drop(columns=[c for c in ("acc", "asa", "accessibility") if c in frame])


def read_dssp_rsa(path):
    if path is None:
        return pd.DataFrame(columns=["chain", "resnum", "ss", "rsa"])
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.lstrip().startswith("#") and "RESIDUE" in line), None)
    if start is None:
        frame = convert_frame(pd.read_csv(path, sep=None, engine="python"))
        for target, aliases in {"chain": ("chain_id",), "resnum": ("residue", "site", "residue_number"), "ss": ("secondary_structure", "structure", "dssp")}.items():
            if target not in frame:
                match = next((c for c in aliases if c in frame), None)
                if match:
                    frame = frame.rename(columns={match: target})
        if "ss" not in frame:
            frame["ss"] = "-"
        frame["resnum"] = frame["resnum"].astype(int)
        return frame[["chain", "resnum", "ss", "rsa"]]
    rows = []
    for raw in lines[start + 1:]:
        if len(raw) < 38 or raw[13:14] == "!":
            continue
        try:
            site = int(raw[5:10].strip())
            area = float(raw[34:38].strip())
        except ValueError:
            continue
        rows.append({"chain": raw[11].strip() or "A", "resnum": site,
                     "ss": raw[16].strip() or "-", "rsa": acc_to_rsa(area, raw[13], dssp=True)})
    return pd.DataFrame(rows, columns=["chain", "resnum", "ss", "rsa"]).drop_duplicates(["chain", "resnum"])
