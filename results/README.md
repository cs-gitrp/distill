# results

Every eval run writes one JSON file here: `<date>-<eval>-<model>.json` with the commit, dataset and eval-set hashes,
config, metrics with confidence intervals, n, sampled failures and the ledger entry id. The public proof page is built
only from these files.

`gpu-ledger.csv` has one row per Kaggle run, failed runs included. `gpu_hours` is the session's wall time with the
accelerator attached (Kaggle bills the session, not the number of cards).
