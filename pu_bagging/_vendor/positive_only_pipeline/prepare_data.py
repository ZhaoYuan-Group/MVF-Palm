





import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv_if_changed(frame: pd.DataFrame, path: Path) -> None:
    
    payload = frame.to_csv(index=False).encode("utf-8")
    if path.is_file() and path.read_bytes() == payload:
        return
    path.write_bytes(payload)


def _normalise_site(value) -> int:
    try:
        number = float(value)
        site = int(number)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid residue number: {value!r}") from exc
    if number != site:
        raise ValueError(f"Residue number must be an integer: {value!r}")
    return site


def _find_pdb(pdb_dir: Path, protein_id: str) -> Path:
    stems = (protein_id, protein_id.split("-")[0])
    for stem in stems:
        for suffix in (".pdb", ".PDB"):
            path = pdb_dir / f"{stem}{suffix}"
            if path.is_file():
                return path
    raise FileNotFoundError(f"PDB not found for {protein_id!r} in {pdb_dir}")


def _read_chains(pdb_path: Path, protein_id: str) -> Dict[str, List[dict]]:
    
    
    
    records = OrderedDict()
    explicit_model_seen = False
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("MODEL"):
                if explicit_model_seen:
                    break
                explicit_model_seen = True
                continue
            if explicit_model_seen and line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")) or len(line) < 27:
                continue
            if line[12:16].strip() != "CA" or line[16].strip() not in {"", "A"}:
                continue
            try:
                chain = line[21].strip() or "A"
                resnum = int(line[22:26].strip())
            except ValueError:
                continue
            icode = line[26].strip()
            resname = line[17:20].strip().upper()
            if resname not in AA3_TO_1:
                continue
            key = (chain, resnum, icode)
            records.setdefault(key, {
                "resnum": resnum, "resname": resname,
                "aa": AA3_TO_1[resname], "icode": icode,
            })

    chains: Dict[str, List[dict]] = OrderedDict()
    seen_numbers = {}
    for (chain, resnum, icode), residue in records.items():
        chain_seen = seen_numbers.setdefault(chain, {})
        if resnum in chain_seen and chain_seen[resnum] != icode:
            raise ValueError(
                f"Ambiguous insertion-code numbering in {protein_id} chain {chain}: "
                f"residue {resnum} occurs more than once"
            )
        chain_seen[resnum] = icode
        chains.setdefault(chain, []).append(residue)
    if not chains:
        raise ValueError(f"No amino-acid chains with CA atoms in {pdb_path}")
    return chains


def _fragment(sequence: str, target_index: int, window_size: int) -> str:
    half = window_size // 2
    start = target_index - half
    end = start + window_size
    left_pad = max(0, -start)
    right_pad = max(0, end - len(sequence))
    core = sequence[max(0, start):min(len(sequence), end)]
    result = "X" * left_pad + core + "X" * right_pad
    if len(result) != window_size:
        raise RuntimeError(f"Internal fragment length error: {len(result)} != {window_size}")
    return result


def _read_positives(
    positive_csv: Path,
    id_col: str,
    chain_col: str,
    site_col: str,
) -> pd.DataFrame:
    frame = pd.read_csv(positive_csv)
    required = {id_col, site_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{positive_csv} is missing columns: {sorted(missing)}")
    selected = pd.DataFrame({
        "ID": frame[id_col].astype(str).str.strip(),
        "Site": frame[site_col].map(_normalise_site),
    })
    if chain_col in frame.columns:
        selected["Chain"] = frame[chain_col].fillna("").astype(str).str.strip()
    else:
        selected["Chain"] = ""
    if (selected["ID"] == "").any():
        raise ValueError("Positive-site input contains an empty protein ID")
    selected = selected.drop_duplicates(["ID", "Chain", "Site"]).reset_index(drop=True)
    return selected


def prepare_dataset(
    positive_csv: Path,
    pdb_dir: Path,
    output_dir: Path,
    id_col: str = "ID",
    chain_col: str = "Chain",
    site_col: str = "Site",
    window_size: int = 31,
    chain_scope: str = "all",
) -> dict:
    if window_size <= 0 or window_size % 2 != 1:
        raise ValueError("window_size must be a positive odd integer")
    if chain_scope not in {"all", "positive_chains"}:
        raise ValueError("chain_scope must be 'all' or 'positive_chains'")
    positive_csv = positive_csv.resolve()
    pdb_dir = pdb_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    positives = _read_positives(positive_csv, id_col, chain_col, site_col)

    all_rows: List[dict] = []
    resolved_positive_keys = set()
    expected_positive_keys = set()
    protein_reports = []
    for protein_id, protein_pos in positives.groupby("ID", sort=True):
        pdb_path = _find_pdb(pdb_dir, protein_id)
        chains = _read_chains(pdb_path, protein_id)

        requested_rows = []
        for row in protein_pos.itertuples(index=False):
            requested_chain = str(row.Chain).strip()
            if not requested_chain:
                if len(chains) != 1:
                    raise ValueError(
                        f"Positive {protein_id}:{row.Site} has no chain, but PDB has "
                        f"multiple chains: {sorted(chains)}"
                    )
                requested_chain = next(iter(chains))
            if requested_chain not in chains:
                raise ValueError(
                    f"Positive chain {requested_chain!r} not found for {protein_id}; "
                    f"available={sorted(chains)}"
                )
            requested_rows.append((requested_chain, int(row.Site)))
        positive_keys = {(protein_id, chain, site) for chain, site in requested_rows}
        expected_positive_keys.update(positive_keys)

        selected_chains: Iterable[str]
        if chain_scope == "all":
            selected_chains = sorted(chains)
        else:
            selected_chains = sorted({chain for chain, _ in requested_rows})

        protein_count = 0
        protein_positive_count = 0
        for chain in selected_chains:
            residues = chains[chain]
            sequence = "".join(item["aa"] for item in residues)
            for seq_index, residue in enumerate(residues):
                
                
                if residue["resname"] != "CYS":
                    continue
                key = (protein_id, chain, int(residue["resnum"]))
                label = int(key in positive_keys)
                if label:
                    resolved_positive_keys.add(key)
                    protein_positive_count += 1
                fragment = _fragment(sequence, seq_index, window_size)
                if fragment[window_size // 2] != "C":
                    raise RuntimeError(f"Fragment centre is not C for {key}")
                all_rows.append({
                    "ID": protein_id,
                    "Fragment": fragment,
                    "Chain": chain,
                    "Site": int(residue["resnum"]),
                    "Chain-Site": f"{chain}:{int(residue['resnum'])}",
                    "Label": label,
                    "SequenceIndex": int(seq_index),
                    "FullSequenceLength": int(len(sequence)),
                    "PDBPath": str(pdb_path),
                })
                protein_count += 1
        protein_reports.append({
            "ID": protein_id,
            "pdb": str(pdb_path),
            "chains_considered": list(selected_chains),
            "cys_sites": protein_count,
            "positive_sites": protein_positive_count,
            "assumed_negative_sites": protein_count - protein_positive_count,
        })

    missing_sites = sorted(expected_positive_keys - resolved_positive_keys)
    if missing_sites:
        raise ValueError(
            f"{len(missing_sites)} listed positive sites are not mapped CYS residues; "
            f"examples={missing_sites[:5]}"
        )

    frame = pd.DataFrame(all_rows).sort_values(["ID", "Chain", "Site"]).reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("No CYS sites were found")
    positive = frame[frame["Label"] == 1].copy()
    negative = frame[frame["Label"] == 0].copy()
    if positive.empty or negative.empty:
        raise RuntimeError(
            f"Both classes are required; positives={len(positive)}, assumed_negatives={len(negative)}"
        )

    model_columns = ["ID", "Fragment", "Chain", "Site", "Chain-Site"]
    positive_path = output_dir / "posi_frg.csv"
    negative_path = output_dir / "nega_frg.csv"
    all_path = output_dir / "all_cys_sites.csv"
    _write_csv_if_changed(positive[model_columns], positive_path)
    _write_csv_if_changed(negative[model_columns], negative_path)
    _write_csv_if_changed(frame, all_path)

    protein_ids = frame["ID"].astype(str)
    summary = {
        "schema_version": 1,
        "positive_source": str(positive_csv),
        "positive_source_sha256": _sha256(positive_csv),
        "pdb_dir": str(pdb_dir),
        "sampling_rule": "listed CYS = positive; every other selected-chain CYS = assumed negative",
        "chain_scope": chain_scope,
        "window_size": window_size,
        "num_proteins": int(frame["ID"].nunique()),
        "num_base_accessions": int(protein_ids.str.split("-").str[0].nunique()),
        "num_sites": int(len(frame)),
        "num_positive": int(len(positive)),
        "num_assumed_negative": int(len(negative)),
        "positive_rate": float(len(positive) / len(frame)),
        "outputs": {
            "positive_csv": str(positive_path.resolve()),
            "negative_csv": str(negative_path.resolve()),
            "all_sites_csv": str(all_path.resolve()),
        },
        "proteins": protein_reports,
    }
    with (output_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate positive and assumed-negative CYS fragments from positive sites"
    )
    parser.add_argument("--positive-sites", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--chain-col", default="Chain")
    parser.add_argument("--site-col", default="Site")
    parser.add_argument("--window-size", type=int, default=31)
    parser.add_argument("--chain-scope", choices=["all", "positive_chains"], default="all")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = prepare_dataset(
        Path(args.positive_sites), Path(args.pdb_dir), Path(args.output_dir),
        args.id_col, args.chain_col, args.site_col, args.window_size, args.chain_scope,
    )
    print(json.dumps({key: summary[key] for key in (
        "num_proteins", "num_sites", "num_positive", "num_assumed_negative", "positive_rate"
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
