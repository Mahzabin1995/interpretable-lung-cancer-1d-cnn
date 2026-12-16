# Verification record

Executed locally during preparation with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, Matplotlib 3.10.8.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lungcnn.run --synthetic --epochs 1 --seeds 42 --bootstrap 10 --permutations 2 --synthetic-size 60 --output runs/full_width_final
```

**18 tests passed.** Full-width, one-epoch end-to-end synthetic run completed successfully after final code changes. Compact integration test also completed. Checked completion manifest, 1,241,794 trainable parameter count, checkpoint round-trip, local outputs, and visually inspected synthetic PCA/t-SNE, ROC/PR and importance plots. Synthetic run included 60 fabricated records, 38 fit, 10 validation, 12 holdout; training-only balancing increased 25/13 to 25/25. No real records or clinical scores were used. No line-coverage software installed, so an 80%+ numerical coverage claim is not made. Tests cover semantic labels, missing/invalid schema, duplicate conflict, split isolation, resampling, scaling, Conv/BN numeric gradients, dropout, pooling, GAP, stable loss, full-width shapes and gradient step, checkpoint and validation overlap, metrics/intervals, paired statistics, permutation importance, and end-to-end CLI.

Not verified:
- Original Kaggle file bytes, version, license, precise historical demographics/labels, or author code.
- Real-data training, external clinical validation, exact published scores, clinical usability, cross-platform determinism or numerical equivalence to an original framework.
- All five real training runs and all 100 epochs in the independent configuration; only short synthetic runs conducted.
- Repository creation or GitHub push at preparation time (see the re-verification section below for the later private push).
- Exact preprint DOI version metadata (landing unavailable at time of review).

Suggested next steps: acquire licensed source data, obtain author-confirmed splits and encoding, resolve duplicate/conflicts and possible reversed class labels, rerun leakage-safe real benchmark, measure coverage with authorized local tooling, compare with matched baseline metrics, examine feature-order sensitivity and external data before any clinical research conclusions. A model trained on this survey is not a validated diagnostic or screening tool.

## Independent re-verification (2026-12-16)

Re-run from the extracted bundle, unmodified source, on Windows 11 with Python 3.11.9, NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, SciPy 1.17.1, Matplotlib 3.11.2. These are newer than the versions recorded above, and pandas 3.1.2 is outside the `pandas>=2,<3` pin in `requirements.txt`; the suite still passed, but the pin was not enforced in this check.

- `python -m compileall` clean; 18 of 18 tests passed (no failures, no skips).
- Measured line+branch coverage with `coverage run --branch --source=lungcnn`: **92% total** (data 89%, eda 100%, evaluate 90%, model 93%, plots 100%, run 93%, train 82%).
- Full-width synthetic run (`--synthetic --epochs 1 --seeds 42 --synthetic-size 60 --bootstrap 10 --permutations 2`) completed; `manifest.json` status reads `SYNTHETIC software test only`, `complete.json` is written, `shape_trace.json` is present, the 1,241,794 trainable-parameter count is asserted by the test suite, and the ROC/PR figure carries the synthetic banner. Synthetic CNN scores after one epoch are near chance (AUROC 0.44 on 12 records); they say nothing about the paper.
- Offline scan: no network imports and no credentials in `lungcnn/` or `tests/`.
- Still not done: real Kaggle data, any paper-reported number, GPU/other-platform determinism.

