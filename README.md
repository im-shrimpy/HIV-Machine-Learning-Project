# Graph Neural Networks vs. Fingerprint Models for HIV Inhibitor Screening

CAI 4105 course project, Fall 2026. Nadav Mitelman-Feit

Compares a graph isomorphism network (GIN, written in PyTorch Geometric) against
logistic regression, a random forest and an MLP on Morgan fingerprints, plus a
descriptor logistic-regression baseline, on `ogbg-molhiv`. Everything is evaluated
under the official OGB scaffold split and under a size-matched random split.

**Main result (scaffold split, test, mean ± std over 5 seeds):** random forest on
fingerprints ROC AUC 0.821 ± 0.007 / AP 0.395 ± 0.005; GIN 0.768 ± 0.011 / 0.265 ± 0.010.
The full report is in [`report/report.pdf`](report/report.pdf).

## Repository layout

```
notebooks/
  1_data_and_features.ipynb   download ogbg-molhiv, splits, RDKit descriptors, Morgan fingerprints, scaffolds
  2_classic_v2.ipynb          descriptor baseline, logistic regression, random forest (scaffold-grouped CV)
  3_MLP_v2.ipynb              MLP sweep, 5 seeds, checkpoint averaging
  4_GIN_v2.ipynb              GIN sweep, 5 seeds, checkpoint averaging
  5_final_results_v2_final.ipynb   builds every table and figure from the saved score arrays
archive_v1/                   first-pass notebooks (v1); kept because results/*_v1_vs_v2.csv compare against them
results/                      saved per-model score arrays (.npy), sweeps, CSV tables, figures
report/                       report.pdf, LaTeX source, figures
```

## Reproducing the main table

**Quickest (no training):** `results/` already contains the saved test and validation
scores of every model and seed. Run `notebooks/5_final_results_v2_final.ipynb`; it
rebuilds `main_table_v2.csv`, `paired_tests.csv`, `threshold_sensitivity.csv`,
`ensembles.csv`, `split_stats.csv`, `ogb_leaderboard_check.csv` and all figures.

**From scratch:** run the notebooks in numeric order in Google Colab (a GPU runtime
is needed for notebook 4; the others run on CPU). Each notebook mounts Google Drive
and reads and writes under `MyDrive/cai4105_project/` (`data/`, `features/`,
`results/`), so create that folder, or change `PROJ` at the top of each notebook.
Notebooks install their own dependencies (`rdkit`, `ogb`, `torch_geometric`) in the
first cell; a local environment can use `requirements.txt`.

## Notes

- Runs are seeded but not bit-reproducible: the scatter operations in PyTorch Geometric
  have no deterministic GPU kernels. Expect agreement within the reported seed spread,
  not identical digits. Bootstrap intervals are also resampled each run, so the last
  digit of a confidence interval can move.
- The RDKit `Ipc` descriptor reaches ~8e47; columns with magnitude above 1e6 get a
  signed log1p transform (per molecule, no label or split information used).
- RDKit returns an empty scaffold string for acyclic molecules; each gets its own
  cross-validation group instead of all sharing one.
- The test set of each split is used once, at the end. Settings were chosen on the
  scaffold training folds (fingerprint models) or on the validation set (MLP, GIN).

## AI tool disclosure

Claude (Anthropic) was used for code review of the notebooks and to help draft the
report text. The v1 notebooks (`archive_v1/`) are my original first pass. The v2
notebooks and results were produced after Claude reviewed v1 for errors and I revised
and re-ran the code: the fixes were the `Ipc` overflow, the empty-scaffold CV grouping,
and the protocol mismatch between the single-epoch MLP and the checkpoint-averaged GIN.
Claude also helped add the paired bootstrap test, the cross-validation reporting and the
OGB leaderboard check to the results notebook. The research question, experimental
design, model implementations and conclusions are my own, and all numbers come from the
code in this repository.
