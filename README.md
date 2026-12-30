# R12 result tables (HOMIE, RTX 4090)

Structure-free tables for all 24 R12 directories. No CIF files.

- Round: #1365 (`LF_TI8F_SM89`) against stock, Chai-1, FoldBench 150, seeds 274-285.
- Scorer kit pinned at `0e69ee9` for every fold and every score.
- Arms built from batch 46: CUDA `39101233a`, C++ `f6fcadaac`.
- 147 of 150 targets fold in every directory. The three refusals (8jgg, 8z9q,
  8oqr) are planner refusals at `trunk.cuh:704`, identical in both arms at
  every seed. No one-sided failures anywhere in the round.
- All 24 `eval/lookup.txt` are byte-identical: `reference pair (FoldBench 9eb9e9a1)`.

Per directory: `run.json`, `summary.csv`, `status.csv`, `eval/lookup.txt`,
`eval/run/prediction_reference.csv`, `eval/run/raw/*.csv`.

`eval/run/detail` (per-sample ligand JSON, 1,090 files a directory, 44 MB
compressed for the round) is held back for size and is available on request.

Pooled twelve seeds: mean DockQ -0.0062 [-0.0213, +0.0041]; share acceptable
-0.93 [-3.29, +0.74]; ligand success -0.3 [-2.2, +2.2]; lDDT-PLI -0.0032
[-0.0096, +0.0043].
