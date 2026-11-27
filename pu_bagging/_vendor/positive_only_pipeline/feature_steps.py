





import argparse
import sys
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from features.rsa_features import read_dssp_rsa, require_rsa


MAINCHAIN_ATOMS = {"N", "CA", "C", "O", "OXT"}
SIDE_DONORS = {"NG", "ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ", "OG", "OG1", "OH", "SG"}
SIDE_ACCEPTORS = {"OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "ND1", "NE2"}
REQUIRED_SITE_COLUMNS = {"ID", "Chain", "Site"}


def _read_sites(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_SITE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame[["ID", "Chain", "Site"]].copy()
    frame["ID"] = frame["ID"].astype(str).str.strip()
    frame["Chain"] = frame["Chain"].astype(str).str.strip().replace("", "A")
    frame["Site"] = frame["Site"].astype(int)
    if frame.duplicated(["ID", "Chain", "Site"]).any():
        raise ValueError(f"Duplicate site rows in {path}")
    return frame


def _find_file(folder: Path, protein_id: str, suffixes) -> Optional[Path]:
    for stem in (protein_id, protein_id.split("-")[0]):
        for suffix in suffixes:
            path = folder / f"{stem}{suffix}"
            if path.is_file():
                return path
    return None


def _site_stem(protein_id: str, chain: str, site: int) -> str:
    return f"{protein_id}_{chain}_{int(site)}"


def _density_path(folder: Path, protein_id: str, chain: str, site: int) -> Path:
    return folder / f"{_site_stem(protein_id, chain, site)}.csv"


def _rsa_path(folder: Path, protein_id: str, chain: str, site: int) -> Path:
    return folder / f"rsa_{_site_stem(protein_id, chain, site)}.csv"


def _hbond_path(folder: Path, protein_id: str, chain: str, site: int) -> Path:
    return folder / f"hbond_sidechain_{_site_stem(protein_id, chain, site)}.csv"


def _read_atoms(pdb_path: Path) -> pd.DataFrame:
    rows = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                chain = line[21].strip() or "A"
                resname = line[17:20].strip().upper()
                resnum = int(line[22:26].strip())
                ins_code = line[26].strip()
                rows.append({
                    "name": line[12:16].strip(), "resname": resname,
                    "chain": chain, "resnum": resnum, "ins_code": ins_code,
                    "x": float(line[30:38]), "y": float(line[38:46]),
                    "z": float(line[46:54]),
                    "res_key": f"{chain}_{resname}_{resnum}{ins_code}",
                })
            except (ValueError, IndexError):
                continue
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No atoms parsed from {pdb_path}")
    return frame


def _standardise_pdb(source_path: Path, output_path: Path) -> None:
    with source_path.open("r", encoding="utf-8", errors="ignore") as source, output_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        output.write("CRYST1  150.000  150.000  150.000  90.00  90.00  90.00 P 1\n")
        for line in source:
            if line.startswith(("ATOM", "HETATM")):
                clean = line.rstrip("\r\n").ljust(80)
                output.write(clean[:54] + f"{1.0:6.2f}{0.0:6.2f}" + clean[66:] + "\n")


def _fcalc_at_atoms(pdb_path: Path, coordinates: np.ndarray, resolution: float) -> np.ndarray:
    try:
        import iotbx.pdb
        import mmtbx.model
    except ImportError as exc:
        raise RuntimeError(
            "ECD generation needs a Phenix/cctbx Python containing iotbx and mmtbx. "
            "Pass that executable through --cctbx-python in the pipeline runner."
        ) from exc
    pdb_input = iotbx.pdb.input(file_name=str(pdb_path))
    model = mmtbx.model.manager(model_input=pdb_input)
    xray_structure = model.get_xray_structure()
    fcalc = xray_structure.structure_factors(d_min=resolution).f_calc()
    fft_map = fcalc.fft_map(resolution_factor=0.25)
    fft_map.apply_volume_scaling()
    map_data = fft_map.real_map_unpadded()
    unit_cell = fft_map.crystal_symmetry().unit_cell()
    densities = []
    for xyz in coordinates:
        fractional = unit_cell.fractionalize(tuple(float(value) for value in xyz))
        densities.append(max(0.0, float(map_data.value_at_closest_grid_point(fractional))))
    return np.asarray(densities, dtype=np.float32)


def generate_ecd(
    site_csv: Path,
    pdb_dir: Path,
    output_dir: Path,
    temp_dir: Path,
    radius: float = 12.0,
    resolution: float = 2.0,
    refresh: bool = False,
) -> None:
    sites = _read_sites(site_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    total = len(sites)
    completed = 0
    for number, (protein_id, group) in enumerate(sites.groupby("ID", sort=True), 1):
        pending = [
            row for row in group.itertuples(index=False)
            if refresh or not _density_path(output_dir, protein_id, row.Chain, row.Site).is_file()
        ]
        completed += len(group) - len(pending)
        if not pending:
            continue
        pdb_path = _find_file(pdb_dir, protein_id, (".pdb", ".PDB"))
        if pdb_path is None:
            raise FileNotFoundError(f"PDB not found for {protein_id}")
        print(f"[ECD {number}/{sites.ID.nunique()}] {protein_id}: {len(pending)} sites")
        atoms = _read_atoms(pdb_path)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", protein_id)
        temp_path = temp_dir / f"tmp_{safe_id}_{os.getpid()}.pdb"
        _standardise_pdb(pdb_path, temp_path)
        try:
            atoms["density"] = _fcalc_at_atoms(
                temp_path, atoms[["x", "y", "z"]].to_numpy(), resolution
            )
        finally:
            if temp_path.exists():
                temp_path.unlink()
        xyz = atoms[["x", "y", "z"]].to_numpy(dtype=np.float32)
        for row in pending:
            target = atoms[(atoms["chain"] == row.Chain) & (atoms["resnum"] == int(row.Site))]
            if target.empty or not (target["resname"] == "CYS").any():
                raise ValueError(f"Target CYS absent from {protein_id} {row.Chain}:{row.Site}")
            center = target[["x", "y", "z"]].to_numpy().mean(axis=0)
            pocket = atoms[np.linalg.norm(xyz - center, axis=1) <= radius]
            result = pocket.groupby(
                ["chain", "resname", "resnum", "res_key"], as_index=False
            )["density"].sum()
            result.to_csv(_density_path(output_dir, protein_id, row.Chain, row.Site), index=False)
            completed += 1
        print(f"  completed {completed}/{total}")


def parse_dssp(path: Optional[Path]) -> pd.DataFrame:
    return read_dssp_rsa(path)[["chain", "resnum", "rsa"]]


def merge_rsa(
    site_csv: Path,
    density_dir: Path,
    dssp_dir: Path,
    output_dir: Path,
    refresh: bool = False,
) -> None:
    sites = _read_sites(site_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    dssp_cache = {}
    for index, row in enumerate(sites.itertuples(index=False), 1):
        output_path = _rsa_path(output_dir, row.ID, row.Chain, row.Site)
        if output_path.is_file() and not refresh:
            continue
        density_path = _density_path(density_dir, row.ID, row.Chain, row.Site)
        if not density_path.is_file():
            raise FileNotFoundError(f"Missing ECD output: {density_path}")
        if row.ID not in dssp_cache:
            dssp_path = _find_file(dssp_dir, row.ID, (".dssp", ".txt"))
            if dssp_path is None:
                raise FileNotFoundError(f"DSSP not found for {row.ID}")
            dssp_cache[row.ID] = parse_dssp(dssp_path)
            if dssp_cache[row.ID].empty:
                raise ValueError(f"No DSSP records parsed for {row.ID}: {dssp_path}")
        density = pd.read_csv(density_path)
        density["resnum"] = density["resnum"].astype(int)
        result = density.merge(dssp_cache[row.ID], on=["chain", "resnum"], how="left")
        require_rsa(result).to_csv(output_path, index=False)
        if index % 100 == 0 or index == len(sites):
            print(f"[RSA] completed {index}/{len(sites)}")


def _all_hbond_roles(pdb_path: Path):
    from Bio.PDB import NeighborSearch, PDBParser

    structure = PDBParser(QUIET=True).get_structure("protein", str(pdb_path))
    model = next(structure.get_models())
    sidechain_atoms = [
        atom for atom in model.get_atoms()
        if atom.get_name().strip() not in MAINCHAIN_ATOMS
    ]
    search = NeighborSearch(sidechain_atoms)
    roles = defaultdict(int)
    for atom in sidechain_atoms:
        residue = atom.get_parent()
        chain = str(residue.get_parent().id).strip() or "A"
        key = (chain, int(residue.id[1]))
        atom_name = atom.get_name().strip()
        for neighbour in search.search(atom.coord, 3.5):
            if neighbour.get_parent() == residue:
                continue
            neighbour_name = neighbour.get_name().strip()
            if atom_name in SIDE_DONORS and neighbour_name in SIDE_ACCEPTORS:
                roles[key] |= 1
            if atom_name in SIDE_ACCEPTORS and neighbour_name in SIDE_DONORS:
                roles[key] |= 2
    return roles


def add_hbonds(
    site_csv: Path,
    rsa_dir: Path,
    pdb_dir: Path,
    output_dir: Path,
    refresh: bool = False,
) -> None:
    sites = _read_sites(site_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    role_cache = {}
    for index, row in enumerate(sites.itertuples(index=False), 1):
        output_path = _hbond_path(output_dir, row.ID, row.Chain, row.Site)
        if output_path.is_file() and not refresh:
            require_rsa(pd.read_csv(output_path))
            continue
        rsa_path = _rsa_path(rsa_dir, row.ID, row.Chain, row.Site)
        if not rsa_path.is_file():
            raise FileNotFoundError(f"Missing RSA output: {rsa_path}")
        if row.ID not in role_cache:
            pdb_path = _find_file(pdb_dir, row.ID, (".pdb", ".PDB"))
            if pdb_path is None:
                raise FileNotFoundError(f"PDB not found for {row.ID}")
            role_cache[row.ID] = _all_hbond_roles(pdb_path)
        frame = require_rsa(pd.read_csv(rsa_path))
        frame["hbond_type"] = [
            role_cache[row.ID].get((str(chain).strip() or "A", int(resnum)), 0)
            for chain, resnum in zip(frame["chain"], frame["resnum"])
        ]
        frame.to_csv(output_path, index=False)
        if index % 100 == 0 or index == len(sites):
            print(f"[H-BOND] completed {index}/{len(sites)}")


def materialize_class_features(
    site_csv: Path,
    source_dir: Path,
    output_dir: Path,
    refresh: bool = False,
) -> None:
    
    sites = _read_sites(site_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    desired_names = {
        _hbond_path(output_dir, row.ID, row.Chain, row.Site).name
        for row in sites.itertuples(index=False)
    }
    
    
    
    for existing in output_dir.glob("hbond_sidechain_*.csv"):
        if existing.name not in desired_names:
            existing.unlink()
    for index, row in enumerate(sites.itertuples(index=False), 1):
        source = _hbond_path(source_dir, row.ID, row.Chain, row.Site)
        target = _hbond_path(output_dir, row.ID, row.Chain, row.Site)
        if not source.is_file():
            raise FileNotFoundError(f"Missing shared H-bond feature: {source}")
        if refresh or not target.is_file():
            shutil.copy2(str(source), str(target))
        if index % 500 == 0 or index == len(sites):
            print(f"[MATERIALIZE] completed {index}/{len(sites)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate GNN features in three explicit stages")
    sub = parser.add_subparsers(dest="command", required=True)
    ecd = sub.add_parser("ecd")
    ecd.add_argument("--site-csv", required=True)
    ecd.add_argument("--pdb-dir", required=True)
    ecd.add_argument("--output-dir", required=True)
    ecd.add_argument("--temp-dir", required=True)
    ecd.add_argument("--radius", type=float, default=12.0)
    ecd.add_argument("--resolution", type=float, default=2.0)
    ecd.add_argument("--refresh", action="store_true")
    rsa = sub.add_parser("rsa")
    rsa.add_argument("--site-csv", required=True)
    rsa.add_argument("--density-dir", required=True)
    rsa.add_argument("--dssp-dir", required=True)
    rsa.add_argument("--output-dir", required=True)
    rsa.add_argument("--refresh", action="store_true")
    hbond = sub.add_parser("hbond")
    hbond.add_argument("--site-csv", required=True)
    hbond.add_argument("--rsa-dir", required=True)
    hbond.add_argument("--pdb-dir", required=True)
    hbond.add_argument("--output-dir", required=True)
    hbond.add_argument("--refresh", action="store_true")
    materialize = sub.add_parser("materialize")
    materialize.add_argument("--site-csv", required=True)
    materialize.add_argument("--source-dir", required=True)
    materialize.add_argument("--output-dir", required=True)
    materialize.add_argument("--refresh", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "ecd":
        generate_ecd(
            Path(args.site_csv), Path(args.pdb_dir), Path(args.output_dir),
            Path(args.temp_dir), args.radius, args.resolution, args.refresh,
        )
    elif args.command == "rsa":
        merge_rsa(
            Path(args.site_csv), Path(args.density_dir), Path(args.dssp_dir),
            Path(args.output_dir), args.refresh,
        )
    elif args.command == "hbond":
        add_hbonds(
            Path(args.site_csv), Path(args.rsa_dir), Path(args.pdb_dir),
            Path(args.output_dir), args.refresh,
        )
    else:
        materialize_class_features(
            Path(args.site_csv), Path(args.source_dir), Path(args.output_dir), args.refresh
        )


if __name__ == "__main__":
    main()
