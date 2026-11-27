# MVF-Palm

MVF-Palm is a multi-view deep learning framework for predicting protein S-palmitoylation sites. This repository provides training and evaluation workflows for three models: sequence-only, structure-only, and sequence–structure fusion. The sequence view uses ESM-2 protein-chain embeddings with a 31-residue window centered on each target site, while the structure view uses residue graphs. An optional Bagging-PU module is provided for negative sample selection.

Run all commands below from the repository root.

## 1. Installation

Python 3.10 and a CUDA-compatible NVIDIA GPU are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment. Install a CUDA-compatible PyTorch build and ensure access to the pretrained `facebook/esm2_t36_3B_UR50D` weights.

## 2. Data preparation

Place the prepared input files in the repository root as follows:

```text
MVF-Palm/
├── data/
│   ├── posi_frg.csv
│   └── nega_frg.csv
├── pdbs/
├── dssp/
├── gnn_feature/
│   ├── pos-results/hbond_data/
│   └── neg-results/hbond_data/
├── main.py
└── run_all.sh
```

Both sample CSV files must contain `ID`, `Site`, `Chain`, and `Fragment`. The preparation stage requires both sequence and precomputed structure inputs, including ECD, RSA and hydrogen-bond features. Data, model checkpoints and structure feature generation tools are not included. See [data/README.md](data/README.md) for input specifications.

If existing structural features contain `acc` instead of `rsa`, convert the positive and negative feature directories separately:

```bash
python scripts/convert_structure_rsa.py --input-dir /path/to/old/hbond_data --output-dir /path/to/new/hbond_data
```

For optional negative sample selection before training, see the [Bagging-PU module](pu_bagging/conservative_selector/README.md).

## 3. Training and evaluation

Run the complete workflow on Linux:

```bash
GPU=0 bash run_all.sh
```

Alternatively, run each stage individually:

```bash
python main.py --mode prepare
python main.py --mode sequence
python main.py --mode structure
python main.py --mode multiview
python main.py --mode summarize
```

The multiview model requires both single-view models trained in the same run. For additional arguments, use:

```bash
python main.py --help
```

## 4. Outputs

Trained models, evaluation metrics, predictions and five-fold comparison results are saved in `results/`. Intermediate features are stored in `cache/`.

The workflow uses site-level stratified five-fold evaluation (not protein-independent splitting), with structural density/RSA normalization fitted before fold splitting. Use new result and cache directories when changing input feature definitions, and retrain rather than reuse old ACC-based structural checkpoints.
