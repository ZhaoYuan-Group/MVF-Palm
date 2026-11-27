import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from scipy.spatial.distance import pdist, squareform
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from .config import CFG
from features.rsa_features import require_rsa


AA_ORDER = list("ARNDCQEGHILKMFPSTWYV")
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_ORDER)}
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
SS_ORDER = ["H", "B", "E", "G", "I", "T", "S", "-", "UNK"]
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
POLAR = set(["R", "N", "D", "Q", "E", "H", "K", "S", "T", "Y", "C", "W"])
CHARGES = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
PKA = {"D": 3.9, "E": 4.1, "H": 6.0, "C": 8.3, "Y": 10.1, "K": 10.5, "R": 12.5}
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}
RESIDUE_MASS = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "Q": 146.15, "E": 147.13, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}
ELEMENT_MASS = {"C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06, "H": 1.008, "P": 30.974}
VDW_RADIUS = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.20, "P": 1.80}
AROMATIC = set(["F", "W", "Y", "H"])


def _dihedral(p0, p1, p2, p3) -> Optional[float]:
    if p0 is None or p1 is None or p2 is None or p3 is None:
        return None
    try:
        p0, p1, p2, p3 = [np.asarray(p, dtype=np.float64) for p in [p0, p1, p2, p3]]
        if not all(point.shape == (3,) and np.isfinite(point).all() for point in [p0, p1, p2, p3]):
            return None
        b0 = -(p1 - p0)
        b1 = p2 - p1
        b2 = p3 - p2
        b1_norm = np.linalg.norm(b1)
        if b1_norm < 1e-12:
            return None
        b1 = b1 / b1_norm
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        x = np.dot(v, w)
        y = np.dot(np.cross(b1, v), w)
        angle = float(np.arctan2(y, x))
        return angle if np.isfinite(angle) else None
    except Exception:
        return None


def _angle_pair(angle: Optional[float]) -> List[float]:
    if angle is None or not np.isfinite(angle):
        return [0.0, 0.0]
    return [float(np.sin(angle)), float(np.cos(angle))]


def _mean_or_zero(values: List[float]) -> float:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return 0.0
    return float(np.mean(finite_values))


def _residue_one_letter(resname: str) -> str:
    return THREE_TO_ONE.get(str(resname).strip().upper(), "X")


def _secondary_structure_features(df: pd.DataFrame) -> np.ndarray:
    ss_col = None
    for candidate in ["dssp", "ss", "secondary_structure"]:
        if candidate in df.columns:
            ss_col = candidate
            break
    features = np.zeros((len(df), len(SS_ORDER)), dtype=np.float32)
    for idx in range(len(df)):
        value = "UNK" if ss_col is None else str(df.iloc[idx][ss_col]).strip().upper()
        if value not in SS_ORDER:
            value = "UNK"
        features[idx, SS_ORDER.index(value)] = 1.0
    return features


def _pseudo_position_features(xyz: np.ndarray) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((0, 1), dtype=np.float32)
    xyz = np.nan_to_num(xyz.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    centroid = xyz.mean(axis=0, keepdims=True)
    dist = np.linalg.norm(xyz - centroid, axis=1)
    denom = float(dist.max()) if float(dist.max()) > 0 else 1.0
    return (dist / denom).reshape(-1, 1).astype(np.float32)


def _residue_physchem_features(resnames: List[str]) -> np.ndarray:
    out = []
    for resname in resnames:
        aa = _residue_one_letter(resname)
        aa_onehot = np.zeros(21, dtype=np.float32)
        aa_onehot[AA_TO_INDEX.get(aa, 20)] = 1.0
        out.append(np.concatenate([
            aa_onehot,
            np.array([
                HYDROPATHY.get(aa, 0.0) / 4.5,
                1.0 if aa in POLAR else 0.0,
                CHARGES.get(aa, 0.0),
                PKA.get(aa, 0.0) / 14.0,
                VOLUME.get(aa, 0.0) / 250.0,
                RESIDUE_MASS.get(aa, 0.0) / 250.0,
            ], dtype=np.float32),
        ]))
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, 27), dtype=np.float32)


def normalize_site(site_value) -> str:
    try:
        return str(int(float(site_value)))
    except (TypeError, ValueError):
        return str(site_value).strip()


def normalize_chain(chain_value) -> Optional[str]:
    if chain_value is None:
        return None
    chain_str = str(chain_value).strip()
    if not chain_str or chain_str.lower() == "nan":
        return None
    return chain_str


def make_exact_key(protein_id: str, chain: str, site: str) -> str:
    return f"{protein_id}|{chain}|{site}"


def make_loose_key(protein_id: str, site: str) -> str:
    return f"{protein_id}|{site}"


def parse_graph_filename(filename: str) -> Optional[Tuple[str, str, str]]:
    match = re.match(r"^hbond_sidechain_(?P<protein_id>.+?)_(?P<chain>[^_]+)_(?P<site>\d+)\.csv$", filename)
    if not match:
        return None
    return match.group("protein_id"), match.group("chain"), match.group("site")


def read_sequence_dataframe(pos_csv: str, neg_csv: str, seq_col: str, id_col: str, site_col: str, chain_col: str) -> pd.DataFrame:
    pos = pd.read_csv(pos_csv)
    neg = pd.read_csv(neg_csv)
    required_cols = {seq_col, id_col, site_col}
    for df_name, df in [("pos_csv", pos), ("neg_csv", neg)]:
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"{df_name} missing required columns: {missing}")

    pos = pos.copy()
    neg = neg.copy()
    pos["label"] = 1
    neg["label"] = 0
    df = pd.concat([pos, neg], ignore_index=True)
    df = df.dropna(subset=[seq_col, id_col, site_col]).reset_index(drop=True)
    df["protein_id"] = df[id_col].astype(str).str.strip()
    df["site_norm"] = df[site_col].map(normalize_site)
    df["chain_norm"] = df[chain_col].map(normalize_chain) if chain_col in df.columns else None
    df["sequence"] = df[seq_col].astype(str) if seq_col in df.columns else ""
    return df


class ProteinGraphBuilder:
    def __init__(self, pdb_dir: str, dist_threshold: float, dssp_dir: Optional[str] = None):
        self.pdb_dir = pdb_dir
        self.dssp_dir = dssp_dir
        self.dist_threshold = dist_threshold
        self.parser = PDBParser(QUIET=True)
        self._dssp_cache: Dict[str, Dict[Tuple[str, int], str]] = {}

    def _get_pdb_path(self, protein_id: str) -> Optional[str]:
        candidates = [
            os.path.join(self.pdb_dir, f"{protein_id}.pdb"),
            os.path.join(self.pdb_dir, f"{protein_id}.PDB"),
            os.path.join(self.pdb_dir, f"{protein_id.split('-')[0]}.pdb"),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _get_dssp_path(self, protein_id: str) -> Optional[str]:
        if not self.dssp_dir:
            return None
        stems = [protein_id, protein_id.split("-")[0]]
        suffixes = [".dssp", ".mkdssp", ".txt", ".tsv", ".csv"]
        for stem in stems:
            for suffix in suffixes:
                path = os.path.join(self.dssp_dir, f"{stem}{suffix}")
                if os.path.exists(path):
                    return path
        return None

    def _parse_dssp_table(self, path: str) -> Dict[Tuple[str, int], str]:
        try:
            df = pd.read_csv(path, sep=None, engine="python")
        except Exception:
            return {}
        df.columns = [str(col).strip().lower() for col in df.columns]
        res_col = next((col for col in ["resnum", "residue", "residue_number", "resid", "resi"] if col in df.columns), None)
        chain_col = next((col for col in ["chain", "chain_id"] if col in df.columns), None)
        ss_col = next((col for col in ["ss", "dssp", "secondary_structure", "structure"] if col in df.columns), None)
        if res_col is None or ss_col is None:
            return {}

        mapping: Dict[Tuple[str, int], str] = {}
        for _, row in df.iterrows():
            try:
                resnum = int(float(row[res_col]))
            except Exception:
                continue
            chain = str(row[chain_col]).strip() if chain_col is not None else ""
            ss = str(row[ss_col]).strip().upper()[:1]
            mapping[(chain, resnum)] = ss if ss in SS_ORDER else "UNK"
        return mapping

    def _parse_dssp_fixed_width(self, path: str) -> Dict[Tuple[str, int], str]:
        mapping: Dict[Tuple[str, int], str] = {}
        in_records = False
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if not in_records:
                        if line.lstrip().startswith("#"):
                            in_records = True
                        continue
                    if len(line) < 17:
                        continue
                    try:
                        resnum = int(line[5:10].strip())
                    except Exception:
                        continue
                    chain = line[11].strip()
                    ss = line[16].strip().upper() or "-"
                    mapping[(chain, resnum)] = ss if ss in SS_ORDER else "UNK"
        except Exception:
            return {}
        return mapping

    def _load_dssp(self, protein_id: str) -> Dict[Tuple[str, int], str]:
        if protein_id in self._dssp_cache:
            return self._dssp_cache[protein_id]
        path = self._get_dssp_path(protein_id)
        if path is None:
            self._dssp_cache[protein_id] = {}
            return {}
        mapping = self._parse_dssp_table(path)
        if not mapping:
            mapping = self._parse_dssp_fixed_width(path)
        self._dssp_cache[protein_id] = mapping
        return mapping

    def _dssp_features(self, chain_ids: List[str], res_idx: np.ndarray, mapping: Dict[Tuple[str, int], str]) -> np.ndarray:
        features = np.zeros((len(res_idx), len(SS_ORDER)), dtype=np.float32)
        for idx, (chain_id, resnum) in enumerate(zip(chain_ids, res_idx)):
            ss = mapping.get((chain_id, int(resnum)), mapping.get(("", int(resnum)), "UNK"))
            if ss not in SS_ORDER:
                ss = "UNK"
            features[idx, SS_ORDER.index(ss)] = 1.0
        return features

    def _get_pdb_coords(self, protein_id: str) -> Optional[Dict[Tuple[str, int], dict]]:
        pdb_path = self._get_pdb_path(protein_id)
        if pdb_path is None:
            return None
        coords: Dict[Tuple[str, int], dict] = {}
        try:
            structure = self.parser.get_structure(protein_id, pdb_path)
            for model in structure:
                for chain in model:
                    chain_id = str(chain.get_id()).strip()
                    for residue in chain:
                        if "CA" not in residue:
                            continue
                        atom_coords = {}
                        atom_elements = []
                        atom_bfactors = []
                        for atom in residue:
                            atom_name = atom.get_name().strip()
                            atom_coords[atom_name] = atom.get_coord()
                            element = str(getattr(atom, "element", "") or atom_name[0]).strip().upper()
                            atom_elements.append(element)
                            atom_bfactors.append(float(atom.get_bfactor()))
                        coords[(chain_id, int(residue.get_id()[1]))] = {
                            "coord": residue["CA"].get_coord(),
                            "plddt": float(residue["CA"].get_bfactor()),
                            "resname": residue.get_resname(),
                            "atom_coords": atom_coords,
                            "atom_elements": atom_elements,
                            "atom_bfactors": atom_bfactors,
                        }
            return coords
        except Exception as exc:
            print(f"[WARN] Failed to parse PDB {pdb_path}: {exc}")
            return None

    def _mean_sample_plddt(self, records: List[dict]) -> Optional[float]:
        values = [float(record.get("plddt", np.nan)) for record in records]
        values = [value for value in values if np.isfinite(value)]
        return float(np.mean(values)) if values else None

    def _target_anchor_features(
        self,
        site: str,
        chain: str,
        chain_ids: List[str],
        res_idx: np.ndarray,
        xyz: np.ndarray,
        records: Dict[Tuple[str, int], dict],
    ) -> np.ndarray:
        try:
            target_resnum = int(float(site))
        except Exception:
            return np.zeros((len(res_idx), 8), dtype=np.float32)

        chain_array = np.asarray(chain_ids).astype(str)
        same_chain = (chain_array == str(chain)).astype(np.float32)
        target_mask = (res_idx == target_resnum) & (chain_array == str(chain))
        if not target_mask.any():
            target_mask = res_idx == target_resnum

        target_record = records.get((str(chain), target_resnum))
        if target_mask.any():
            target_coord = xyz[np.where(target_mask)[0][0]]
            target_available = 1.0
        elif target_record is not None and "coord" in target_record:
            target_coord = np.asarray(target_record["coord"], dtype=np.float32)
            target_available = 1.0
        else:
            target_coord = np.zeros(3, dtype=np.float32)
            target_available = 0.0

        seq_delta = res_idx.astype(np.float32) - float(target_resnum)
        abs_seq_delta = np.abs(seq_delta)
        seq_denom = float(abs_seq_delta.max()) if float(abs_seq_delta.max()) > 0 else 1.0
        signed_seq_dist = seq_delta / seq_denom
        abs_seq_dist = abs_seq_delta / seq_denom

        if target_available > 0:
            spatial_dist = np.linalg.norm(xyz.astype(np.float32) - target_coord.reshape(1, 3), axis=1)
            spatial_denom = float(spatial_dist.max()) if float(spatial_dist.max()) > 0 else 1.0
            spatial_dist_norm = spatial_dist / spatial_denom
            within_contact_radius = ((spatial_dist < self.dist_threshold) & (~target_mask)).astype(np.float32)
        else:
            spatial_dist_norm = np.zeros(len(res_idx), dtype=np.float32)
            within_contact_radius = np.zeros(len(res_idx), dtype=np.float32)

        anchor = np.stack(
            [
                target_mask.astype(np.float32),
                same_chain,
                abs_seq_dist.astype(np.float32),
                signed_seq_dist.astype(np.float32),
                spatial_dist_norm.astype(np.float32),
                within_contact_radius.astype(np.float32),
                (abs_seq_delta <= 1).astype(np.float32),
                np.full(len(res_idx), target_available, dtype=np.float32),
            ],
            axis=1,
        )
        return np.nan_to_num(anchor.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def _dihedral_features(self, records: Dict[Tuple[str, int], dict], chain_ids: List[str], res_idx: np.ndarray) -> np.ndarray:
        features = []
        for chain_id, resnum in zip(chain_ids, res_idx):
            current = records.get((chain_id, int(resnum)), {})
            prev_record = records.get((chain_id, int(resnum) - 1), {})
            next_record = records.get((chain_id, int(resnum) + 1), {})
            atoms = current.get("atom_coords", {})
            prev_atoms = prev_record.get("atom_coords", {})
            next_atoms = next_record.get("atom_coords", {})

            phi = _dihedral(prev_atoms.get("C"), atoms.get("N"), atoms.get("CA"), atoms.get("C")) if prev_atoms else None
            psi = _dihedral(atoms.get("N"), atoms.get("CA"), atoms.get("C"), next_atoms.get("N")) if next_atoms else None
            omega = _dihedral(prev_atoms.get("CA"), prev_atoms.get("C"), atoms.get("N"), atoms.get("CA")) if prev_atoms else None
            row = _angle_pair(phi) + _angle_pair(psi) + _angle_pair(omega)

            chi_defs = [
                ("N", "CA", "CB", "CG"),
                ("CA", "CB", "CG", "CD"),
                ("CB", "CG", "CD", "CE"),
                ("CG", "CD", "CE", "NZ"),
                ("CD", "CE", "NZ", "NH1"),
            ]
            for a0, a1, a2, a3 in chi_defs:
                row.extend(_angle_pair(_dihedral(atoms.get(a0), atoms.get(a1), atoms.get(a2), atoms.get(a3))))
            features.append(row[:16])
        return np.asarray(features, dtype=np.float32) if features else np.zeros((0, 16), dtype=np.float32)

    def _atomic_features(self, records: Dict[Tuple[str, int], dict], chain_ids: List[str], res_idx: np.ndarray) -> np.ndarray:
        rows = []
        for chain_id, resnum in zip(chain_ids, res_idx):
            record = records.get((chain_id, int(resnum)), {})
            elements = record.get("atom_elements", [])
            bfactors = record.get("atom_bfactors", [])
            atom_names = set(record.get("atom_coords", {}).keys())
            aa = _residue_one_letter(record.get("resname", "UNK"))
            masses = [ELEMENT_MASS.get(element, 0.0) for element in elements]
            radii = [VDW_RADIUS.get(element, 0.0) for element in elements]
            sidechain_atoms = [name for name in atom_names if name not in {"N", "CA", "C", "O", "OXT"}]
            rows.append([
                _mean_or_zero(masses) / 32.0,
                _mean_or_zero(bfactors) / 100.0,
                len(sidechain_atoms) / max(len(atom_names), 1),
                CHARGES.get(aa, 0.0),
                0.0,
                1.0 if aa in AROMATIC else 0.0,
                _mean_or_zero(radii) / 2.0,
            ])
        return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 7), dtype=np.float32)

    def _supplementary_structure_features(
        self,
        df: pd.DataFrame,
        records: Dict[Tuple[str, int], dict],
        chain_ids: List[str],
        res_idx: np.ndarray,
        xyz: np.ndarray,
        dssp_mapping: Dict[Tuple[str, int], str],
    ) -> np.ndarray:
        resnames = [records.get((chain_id, int(resnum)), {}).get("resname", "UNK") for chain_id, resnum in zip(chain_ids, res_idx)]
        dssp_ss = [dssp_mapping.get((chain_id, int(resnum)), dssp_mapping.get(("", int(resnum)), "UNK")) for chain_id, resnum in zip(chain_ids, res_idx)]
        dssp_df = df.copy()
        dssp_df["dssp"] = dssp_ss
        parts = [
            _secondary_structure_features(dssp_df),
            self._dihedral_features(records, chain_ids, res_idx),
            self._atomic_features(records, chain_ids, res_idx),
            _pseudo_position_features(xyz),
            _residue_physchem_features(resnames),
        ]
        return np.nan_to_num(np.hstack(parts).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def build_graph(self, csv_path: str, label: int) -> Optional[Data]:
        filename = os.path.basename(csv_path)
        parsed = parse_graph_filename(filename)
        if parsed is None:
            return None

        protein_id, chain, site = parsed
        pdb_records = self._get_pdb_coords(protein_id)
        if not pdb_records:
            return None
        dssp_mapping = self._load_dssp(protein_id) if CFG.use_dssp_features else {}

        try:
            df = pd.read_csv(csv_path)
            df.columns = [col.lower() for col in df.columns]
            required = {"resnum", "density", "rsa", "hbond_type"}
            if not required.issubset(df.columns):
                return None
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna(subset=["resnum", "density", "rsa", "hbond_type"]).reset_index(drop=True)
            if df.empty:
                return None

            df["chain_key"] = df["chain"].astype(str).str.strip() if "chain" in df.columns else chain
            df["pdb_record"] = [pdb_records.get((chain_id, int(res_num))) for chain_id, res_num in zip(df["chain_key"], df["resnum"])]
            df = df.dropna(subset=["pdb_record"]).reset_index(drop=True)
            if df.empty:
                return None

            sample_plddt = self._mean_sample_plddt(df["pdb_record"].tolist())
            if sample_plddt is not None and sample_plddt < CFG.min_sample_plddt:
                return None

            xyz = np.vstack([record["coord"] for record in df["pdb_record"].values])
            res_idx = df["resnum"].astype(int).values
            chain_ids = df["chain_key"].astype(str).tolist()
            node_cont = df[["density", "rsa"]].values.astype(np.float32)
            node_cont = np.nan_to_num(node_cont.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            hbond_raw = np.clip(df["hbond_type"].astype(int).values, 0, 3)
            hbond_onehot = np.eye(4, dtype=np.float32)[hbond_raw]
            supplementary_features = self._supplementary_structure_features(
                df=df,
                records=pdb_records,
                chain_ids=chain_ids,
                res_idx=res_idx,
                xyz=xyz,
                dssp_mapping=dssp_mapping,
            )
            feature_parts = [node_cont, hbond_onehot, supplementary_features]
            if CFG.use_target_anchor_features:
                feature_parts.append(
                    self._target_anchor_features(
                        site=site,
                        chain=chain,
                        chain_ids=chain_ids,
                        res_idx=res_idx,
                        xyz=xyz,
                        records=pdb_records,
                    )
                )
            node_features = np.nan_to_num(
                np.hstack(feature_parts).astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            if len(df) == 1:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                edge_attr = torch.zeros((0, 3), dtype=torch.float32)
            else:
                dist_matrix = squareform(pdist(xyz))
                row, col = np.where((dist_matrix < self.dist_threshold) & (dist_matrix > 0))
                edge_index = torch.tensor(np.array([row, col]), dtype=torch.long)
                edge_attrs = []
                for i, j in zip(row, col):
                    inv_dist = 1.0 / (dist_matrix[i, j] + 1e-6)
                    seq_dist = abs(res_idx[i] - res_idx[j])
                    seq_dist_value = np.log1p(float(seq_dist)) if CFG.edge_seq_dist_log1p else float(seq_dist)
                    edge_attrs.append([inv_dist, seq_dist_value, 1.0 if seq_dist == 1 else 0.0])
                edge_attr_np = np.nan_to_num(np.asarray(edge_attrs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                edge_attr = torch.tensor(edge_attr_np, dtype=torch.float32) if edge_attrs else torch.zeros((0, 3), dtype=torch.float32)

            graph = Data(
                x=torch.tensor(node_features, dtype=torch.float32),
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=torch.tensor([label], dtype=torch.float32),
            )
            graph.residue_numbers = torch.tensor(res_idx, dtype=torch.long)
            target_resnum = int(float(site))
            chain_array = np.asarray(chain_ids).astype(str)
            target_node_mask = (res_idx == target_resnum) & (chain_array == str(chain))
            if not target_node_mask.any():
                target_node_mask = res_idx == target_resnum
            graph.target_node_mask = torch.tensor(target_node_mask, dtype=torch.bool)
            graph.coords = torch.tensor(xyz, dtype=torch.float32)
            graph.sample_plddt = float(sample_plddt) if sample_plddt is not None else 0.0
            graph.dssp_available = bool(dssp_mapping)
            graph.target_resnum = target_resnum
            graph.target_present = bool(((res_idx == target_resnum) & (chain_array == str(chain))).any())
            graph.sample_key = make_exact_key(protein_id, chain, site)
            graph.sample_loose_key = make_loose_key(protein_id, site)
            graph.filename = filename
            graph.num_residues = int(df.shape[0])
            return graph
        except Exception:
            return None


def collect_graphs(builder: ProteinGraphBuilder, pos_dir: str, neg_dir: str) -> Dict[str, Data]:
    pos_paths = [os.path.join(pos_dir, name) for name in os.listdir(pos_dir) if name.endswith(".csv")]
    neg_paths = [os.path.join(neg_dir, name) for name in os.listdir(neg_dir) if name.endswith(".csv")]
    for path in pos_paths + neg_paths:
        require_rsa(pd.read_csv(path))

    graph_by_key: Dict[str, Data] = {}
    duplicate_keys = set()
    for label, paths in [(1, pos_paths), (0, neg_paths)]:
        for path in tqdm(paths, desc=f"Build graphs label={label}"):
            graph = builder.build_graph(path, label)
            if graph is None:
                continue
            if graph.sample_key in graph_by_key:
                duplicate_keys.add(graph.sample_key)
            graph_by_key[graph.sample_key] = graph

    if duplicate_keys:
        raise ValueError(f"Duplicate graph keys found: {sorted(list(duplicate_keys))[:5]}")
    if not graph_by_key:
        raise RuntimeError("No valid graphs were built from the graph directories.")
    return graph_by_key


def summarize_graph_collection(graphs_by_exact: Dict[str, Data]) -> dict:
    node_counts = []
    edge_counts = []
    undirected_edge_counts = []
    undirected_densities = []
    anomalies = []

    for key, graph in graphs_by_exact.items():
        num_nodes = int(graph.x.shape[0])
        num_edges = int(graph.edge_index.shape[1])
        num_undirected_edges = num_edges // 2
        node_counts.append(num_nodes)
        edge_counts.append(num_edges)
        undirected_edge_counts.append(num_undirected_edges)
        undirected_density = (2.0 * num_undirected_edges / max(num_nodes * (num_nodes - 1), 1)) if num_nodes > 1 else 0.0
        undirected_densities.append(undirected_density)

        reasons = []
        if num_nodes < 3:
            reasons.append("too_few_nodes")
        if num_edges == 0:
            reasons.append("no_edges")
        if graph.x.numel() > 0 and not np.isfinite(graph.x.cpu().numpy()).all():
            reasons.append("non_finite_node_features")
        if graph.edge_attr.numel() > 0 and not np.isfinite(graph.edge_attr.cpu().numpy()).all():
            reasons.append("non_finite_edge_features")
        if undirected_density > 0.8:
            reasons.append("very_dense_graph")
        if reasons:
            anomalies.append({
                "sample_key": key,
                "filename": getattr(graph, "filename", ""),
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "num_undirected_edges": num_undirected_edges,
                "undirected_density": undirected_density,
                "reasons": reasons,
            })

    def _stats(values: List[float]) -> dict:
        if not values:
            return {"count": 0}
        arr = np.array(values)
        return {
            "count": int(arr.size),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
        }

    return {
        "num_graphs": len(graphs_by_exact),
        "node_count_stats": _stats(node_counts),
        "edge_count_stats_directed": _stats(edge_counts),
        "edge_count_stats_undirected": _stats(undirected_edge_counts),
        "density_stats_undirected": _stats(undirected_densities),
        "anomaly_count": len(anomalies),
        "anomalies_preview": anomalies[:50],
    }


def resolve_graph(graphs_by_exact: Dict[str, Data], graphs_by_loose: Dict[str, List[str]], protein_id: str, site: str, chain: Optional[str]) -> Optional[Data]:
    if chain is not None:
        graph = graphs_by_exact.get(make_exact_key(protein_id, chain, site))
        if graph is not None:
            return graph
    candidates = graphs_by_loose.get(make_loose_key(protein_id, site), [])
    if len(candidates) == 1:
        return graphs_by_exact[candidates[0]]
    return None


def align_samples_with_graphs(df: pd.DataFrame, graphs_by_exact: Dict[str, Data], strict: bool = True) -> pd.DataFrame:
    graphs_by_loose: Dict[str, List[str]] = {}
    for exact_key, graph in graphs_by_exact.items():
        graphs_by_loose.setdefault(graph.sample_loose_key, []).append(exact_key)

    matched_graphs = []
    unmatched_rows = []
    for idx, row in df.iterrows():
        graph = resolve_graph(graphs_by_exact, graphs_by_loose, row["protein_id"], row["site_norm"], row["chain_norm"])
        matched_graphs.append(graph)
        if graph is None:
            unmatched_rows.append(idx)

    if unmatched_rows and strict:
        preview = df.loc[unmatched_rows[:5], ["protein_id", "site_norm", "chain_norm"]].to_dict("records")
        raise ValueError(f"Failed to align {len(unmatched_rows)} samples with graph view. Examples: {preview}")

    aligned = df.copy()
    aligned["graph"] = matched_graphs
    aligned = aligned.dropna(subset=["graph"]).reset_index(drop=True)
    if aligned.empty:
        raise RuntimeError("No aligned samples remain after graph matching.")
    print(f"[INFO] Aligned {len(aligned)}/{len(df)} samples with graph view.")
    return aligned


def _dense_undirected_adj(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.bool)
    if edge_index.numel() > 0:
        row = edge_index[0].cpu().long()
        col = edge_index[1].cpu().long()
        valid = (row >= 0) & (row < num_nodes) & (col >= 0) & (col < num_nodes) & (row != col)
        adj[row[valid], col[valid]] = True
        adj[col[valid], row[valid]] = True
    adj.fill_diagonal_(False)
    return adj


def compute_topology_node_features(graph: Data) -> torch.Tensor:
    num_nodes = int(graph.num_nodes)
    if num_nodes <= 0:
        return torch.zeros((0, 6), dtype=torch.float32)

    adj = _dense_undirected_adj(graph.edge_index, num_nodes)
    adj_float = adj.to(torch.float32)
    degree = adj_float.sum(dim=1)
    denom = max(num_nodes - 1, 1)

    clustering = torch.zeros(num_nodes, dtype=torch.float32)
    for node_idx in range(num_nodes):
        neighbors = adj[node_idx].nonzero(as_tuple=False).view(-1)
        k = int(neighbors.numel())
        if k >= 2:
            linked = adj[neighbors][:, neighbors].to(torch.float32).sum()
            clustering[node_idx] = linked / float(k * (k - 1))

    neighbor_degree_sum = torch.matmul(adj_float, degree)
    neighbor_degree_mean = neighbor_degree_sum / degree.clamp_min(1.0)
    neighbor_degree_sq_sum = torch.matmul(adj_float, degree.pow(2))
    neighbor_degree_var = neighbor_degree_sq_sum / degree.clamp_min(1.0) - neighbor_degree_mean.pow(2)
    neighbor_degree_std = neighbor_degree_var.clamp_min(0.0).sqrt()

    two_hop = torch.matmul(adj_float, adj_float) > 0
    two_hop = two_hop & ~adj & ~torch.eye(num_nodes, dtype=torch.bool)
    two_hop_count = two_hop.to(torch.float32).sum(dim=1)

    features = torch.stack(
        [
            degree / denom,
            torch.log1p(degree) / np.log1p(denom),
            clustering,
            neighbor_degree_mean / denom,
            neighbor_degree_std / denom,
            two_hop_count / denom,
        ],
        dim=1,
    )
    return torch.nan_to_num(features.float(), nan=0.0, posinf=0.0, neginf=0.0)


def to_structure_only_graph(graph: Data, feature_mode: str) -> Data:
    out = graph.clone()
    if not hasattr(out, "target_node_mask"):
        target_node_mask = None
        if CFG.use_target_anchor_features and graph.x.dim() == 2 and graph.x.shape[1] >= 8:
            anchor_mask = graph.x[:, -8] > 0.5
            if bool(anchor_mask.any()):
                target_node_mask = anchor_mask
        if target_node_mask is None and hasattr(graph, "residue_numbers") and hasattr(graph, "target_resnum"):
            target_resnum = torch.as_tensor(graph.target_resnum, dtype=torch.long).reshape(-1)[0]
            target_node_mask = graph.residue_numbers.long() == target_resnum
        if target_node_mask is None:
            target_node_mask = torch.zeros(int(graph.num_nodes), dtype=torch.bool)
        out.target_node_mask = target_node_mask.bool()
    if feature_mode == "topology":
        out.x = compute_topology_node_features(graph)
        out.edge_attr = torch.ones((out.edge_index.shape[1], 1), dtype=torch.float32)
    elif feature_mode in {"structure", "existing_graph"}:
        out.x = torch.nan_to_num(out.x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        out.edge_attr = torch.nan_to_num(out.edge_attr.float(), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        raise ValueError(f"Unsupported structure feature mode: {feature_mode}")
    return out


class GraphOnlyDataset(Dataset):
    def __init__(self, graphs: List[Data], labels: np.ndarray):
        self.graphs = graphs
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.graphs[idx], torch.tensor(self.labels[idx], dtype=torch.float32)


def collate_graph_only(batch):
    graphs, labels = zip(*batch)
    return Batch.from_data_list(list(graphs)), torch.stack(labels, dim=0)
