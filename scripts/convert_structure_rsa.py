import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.rsa_features import convert_frame


def main():
    parser = argparse.ArgumentParser(description="Convert legacy structure CSVs to Tien2013 RSA in a new directory")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.input_dir.resolve() == args.output_dir.resolve():
        raise ValueError("Use a separate output directory to preserve legacy features")
    paths = sorted(args.input_dir.glob("*.csv"))
    if not paths:
        raise ValueError("No input CSV files found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = args.output_dir / path.name
        if target.exists():
            raise FileExistsError(target)
        convert_frame(pd.read_csv(path)).to_csv(target, index=False)
    print(f"Converted {len(paths)} files to RSA: {args.output_dir}")


if __name__ == "__main__":
    main()
