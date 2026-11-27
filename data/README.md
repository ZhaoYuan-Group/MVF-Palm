# Input Data

Save positive and negative tables as `posi_frg.csv` and `nega_frg.csv`. Both should contain `ID,Site,Chain,Fragment`; labels are assigned from the input file.

| Column | Meaning |
|---|---|
| `ID` | Protein identifier matching the PDB filename |
| `Site` | Target residue number in the PDB |
| `Chain` | PDB chain identifier |
| `Fragment` | Sequence fragment centered on the target; boundaries may be padded with X |

The original reader requires `Fragment` even for structure-only training.

Place structure features under `gnn_feature/{pos-results,neg-results}/hbond_data/`, relative to the project root. Filenames must follow `hbond_sidechain_{ID}_{Chain}_{Site}.csv`.

Required columns are `resnum,density,rsa,hbond_type`; including `chain` is recommended. Each row describes a residue whose number maps to the PDB. Use the original pipeline's 0–3 encoding for `hbond_type`.

Place PDB files at `pdbs/{ID}.pdb` and DSSP files at `dssp/{ID}.dssp`. The original reader also supports DSSP tables with columns such as `resnum,chain,ss`.

This release starts from prepared structure features. It does not include ECD/RSA/hydrogen-bond generation tools, real datasets, or weights. Copy the complete corresponding experiment inputs into this project. Empty directories or synthetic replacement features do not reproduce the experiment.

The `prepare` stage checks required directories, sample mappings, graph dimensions, and cross-view alignment.
