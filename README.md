# Interpretable 1D CNN for Symptom-Based Lung Cancer Prediction

**Research spotlight:** [Mahzabin Binte Rahman](https://scholar.google.com/citations?user=2YdyhAoAAAAJ&hl=en) · Trine University (affiliation in the supplied manuscript) · [GitHub: Mahzabin1995](https://github.com/Mahzabin1995)

A reproducible, offline research companion for examining the enhanced 1D convolutional neural network described in *Interpretable Deep Learning for Symptom-Based Lung Cancer Prediction Using a 1D CNN Framework*. This project translates the manuscript's convolutional feature extraction, imbalance handling, regularization and exploratory explainability into an inspectable Python implementation, with rigorous data-integrity checks, reproducible split isolation, transparent validation and matched tabular baselines.

**Research only.** The software classifies survey dataset labels; it does not diagnose lung cancer, estimate validated personal cancer risk, identify stage or support clinical screening decisions. No clinical deployment or external clinical validation has been demonstrated. The newly generated AI-assisted code is an independent reconstruction, not the original authors' training scripts. The original dataset was not downloaded or trained during preparation; synthetic software tests are separate from paper-reported findings.

## 1. Study and research contributions

Manuscript title: *Interpretable Deep Learning for Symptom-Based Lung Cancer Prediction Using a 1D CNN Framework*.

Authors in supplied manuscript order: Omar Faruque Siyam, Shajedul Hasan Arman, Mahzabin Binte Rahman, Jarin Sultana Asha, Md. Faishal Ahmed Rudro (corresponding author), Mohammad Yasin and Afiah Rahman. The coauthor's public [publication list](https://sh-arman.github.io/website/) identifies a Zenodo preprint from 2025 and links [concept DOI](https://doi.org/10.5281/zenodo.17428159). A secondary bibliography identifies version DOI [10.5281/zenodo.17428160](https://doi.org/10.5281/zenodo.17428160). The landing-page metadata could not be retrieved during preparation; confirm the exact version and author order before final citation. Do not describe this as a peer-reviewed journal publication without confirming one.

**Mahzabin Binte Rahman's contributions:** The authors' contribution section credits Mahzabin with experimental verification, literature synthesis and result formatting. These are valuable responsibilities in the reliability and communication of a biomedical machine-learning study: the verification work supports careful interpretation of experimental findings, literature synthesis connects the study with related research, and clear presentation improves the accessibility of model evaluation. Her affiliation in this manuscript is Trine University, Detroit, Michigan, United States.

The paper credits Siyam with implementing the CNN, optimizing training and evaluating performance, and Rudro with conceptualization, framework design, research supervision and leading manuscript preparation. The full documented role allocation is in [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md). New software maintenance or code review by Mahzabin should be credited when actually performed, with proper provenance, not represented as historical authorship of this new companion.

## 2. Motivation and objectives

Symptom survey data offer a useful educational context for investigating model behavior under class imbalance and understanding how deep learning compares with conventional tabular models. The research explores:
- Learning interactions across a fixed sequence of 15 demographic, behavioral and symptom variables.
- Balancing only the training cohort and regularizing the neural network.
- Evaluating discriminatory performance, errors and uncertainty.
- Exploring associations and model-specific importance, without treating correlations as clinical causal evidence.
- Supporting reproducible experimental verification and independent assessment through an auditable local workflow.

The National Cancer Institute describes evidence for low-dose CT screening in selected high-risk populations, not survey-based CNN diagnosis: https://www.cancer.gov/types/lung/hp/lung-screening-pdq. This code is not a clinical alternative to validated screening or diagnostic assessment.

## 3. Dataset description and access

**Original dataset cited by the manuscript:** [Jillani SofTech — Lung Cancer Detection (Kaggle)](https://www.kaggle.com/datasets/jillanisofttech/lung-cancer-detection).

The supplied manuscript reports 309 observations and 15 features plus one binary outcome. It reports 270 No Cancer and 39 Cancer records (87.38%/12.62%). However, public examples of the commonly circulated 309-row survey CSV report 270 YES and 39 NO, the opposite semantic class distribution. These are secondary sources, not independent confirmation of the exact manuscript CSV. The original Kaggle page was reachable but its raw rows/license were not retrievable through the research interface. This discrepancy must be resolved against a locally downloaded, versioned source CSV and, for exact replication, the authors' actual label encoder. Never flip labels to match a manuscript chart.

| Feature | Raw source format expected | Companion interpretation |
|---|---|---|
| AGE | numeric | Age in years |
| GENDER | M / F | M=1, F=0 as specified by manuscript; source binary coding, not a complete representation of gender |
| SMOKING | 1/2 | Reported smoking indicator |
| YELLOW_FINGERS | 1/2 | Reported finger yellowing |
| ANXIETY | 1/2 | Reported anxiety |
| PEER_PRESSURE | 1/2 | Reported peer pressure |
| CHRONIC_DISEASE | 1/2 | Reported chronic disease |
| FATIGUE | 1/2 | Reported fatigue |
| ALLERGY | 1/2 | Reported allergy |
| WHEEZING | 1/2 | Reported wheezing |
| ALCOHOL_CONSUMING | 1/2 | Reported alcohol consumption |
| COUGHING | 1/2 | Reported coughing |
| SHORTNESS_OF_BREATH | 1/2 | Reported shortness of breath |
| SWALLOWING_DIFFICULTY | 1/2 | Reported difficulty swallowing |
| CHEST_PAIN | 1/2 | Reported chest pain |
| LUNG_CANCER | YES / NO | Target survey label: YES=1, NO=0 |

After checking the data dictionary, binary symptom fields use raw 1=No and 2=Yes, converted into 0/1. Input column aliases normalize trailing whitespace and spaces/underscores. Order after encoding follows the table above; exact original source column order and ReLU activation details were not established. Reject unexpected columns, missing fields, anomalous values, nonsemantic targets or conflicting feature-profile labels instead of guessing. Data acquisition, privacy and provenance requirements: [data/README.md](data/README.md).

**Sample independence:** Exact duplicate profiles with matching outcomes are collapsed before splitting. Conflicting outcomes for identical profiles cause a stop; they require provenance assessment or a group-aware protocol rather than arbitrary relabeling. If patient/site IDs exist, the source schema alone is insufficient; a patient/site-grouped external validation protocol is required. The number of original independent patients cannot be inferred from the number of rows.

## 4. Proposed architecture and companion protocol

```mermaid
flowchart TD
    A[Local survey CSV: 15 features and outcome] --> B[Validate semantic labels and duplicate profiles]
    B --> C[Stratified holdout 80/20]
    C --> D[Development 80%: fit 80% / validation 20%]
    C --> E[Untouched held-out test 20%]
    D --> F[Fit standard scaler on fitting data only]
    F --> G[Training-only minority resampling]
    G --> H[Reshape B x 15 x 1]
    H --> I[Conv 128, BN, ReLU, Conv 128, max pool, dropout]
    I --> J[Conv 256, BN, ReLU, Conv 256, max pool, dropout]
    J --> K[Conv 512, BN, ReLU, dropout, Conv 256]
    K --> L[Global average pooling]
    L --> M[Dense 256 / 128 / 64, BN and dropout]
    M --> N[2 logits, softmax scores]
    D --> O[Validation early stopping]
    N --> O
    O --> P[Restore best frozen checkpoint]
    P --> Q[Test metrics and uncertainty]
    E --> Q
    P --> R[Validation permutation importance]
    F --> S[Logistic regression and random forest baselines]
    S --> Q
```

The code uses a full NumPy CNN with analytic reverse-mode gradients, Adam and local NPZ weights. No deep-learning framework, GPU, cloud API, remote model download or inference endpoint is required. The sequence is a fixed feature ordering, not a temporal signal; convolution learns local patterns along that arbitrary feature order. A feature-order sensitivity analysis would be an important independent extension.

### Table 3 reconstruction

All convolutions use kernel 3, stride 1, same-length zero padding, bias and ReLU (choice where undocumented); pooling size/stride 2, valid/floor. BN is implemented after the first conv in each block and after the first dense layer, with ReLU after normalization. Dropout 0.2 is used at the six locations shown. Output logits are converted to probabilities with stable softmax only for evaluation.

| Layer | Output shape per example | Trainable parameters in companion |
|---|---|---:|
| Input | 15×1 | 0 |
| Conv1D 1→128 | 15×128 | 512 |
| BatchNorm | 15×128 | 256 |
| Conv1D 128→128 | 15×128 | 49,280 |
| MaxPool + dropout | 7×128 | 0 |
| Conv1D 128→256 | 7×256 | 98,560 |
| BatchNorm | 7×256 | 512 |
| Conv1D 256→256 | 7×256 | 196,864 |
| MaxPool + dropout | 3×256 | 0 |
| Conv1D 256→512 | 3×512 | 393,728 |
| BatchNorm + dropout | 3×512 | 1,024 |
| Conv1D 512→256 | 3×256 | 393,472 |
| Global average pooling | 256 | 0 |
| Dense 256→256 | 256 | 65,792 |
| BatchNorm + dropout | 256 | 512 |
| Dense 256→128 + dropout | 128 | 32,896 |
| Dense 128→64 + dropout | 64 | 8,256 |
| Dense 64→2 | 2 | 130 |
| **Total** | | **1,241,794** |

Trainable counts computed from (kernel × in channels + 1) × out channels for ordinary convolutions, (in + 1) × out for dense, and 2 × channels for BN. Running mean/variance are 2,304 additional nontrainable state values. Several published Table 3 conv parameter entries are inconsistent with the layer dimensions and kernel given; do not use them as the reconstructed count. This is a fairly large network for fewer than 309 unique examples; efficiency and overfitting must be measured rather than assumed.

## 5. Training dataset, training settings and evaluation design

| Setting | Manuscript | Independent companion |
|---|---|---|
| Original dataset | 309 rows | Audit actual file, no fabricated count |
| Balancing | Upsampled entire dataset to 540 as described | Split original unique rows first; only fit partition resampled; report actual counts |
| Holdout | 80/20, 108 balanced test records reported | 80/20 stratified original rows; inner 80/20 on development (~64/16/20 overall) |
| Standard scaling | StandardScaler | Fit only original fitting rows, transform all partitions |
| Feature shape | N×15×1 | N×15×1 |
| Loss | Categorical cross entropy | Stable softmax cross entropy on logits, label indices 0/1 |
| Optimizer | Adam | Adam; LR 0.001, beta1 .9, beta2 .999, eps 1e-8 |
| Epochs, batch size, patience | Hyperparameters not numerically specified; convergence at epoch 63 discussed | Defaults 100 max epochs, 32 batch, patience 12, min improvement 1e-6 |
| Activation | Softmax output; hidden details unspecified | ReLU, BN eps 1e-5, running-stat update .1, dropout .2 |
| Repeated runs | Abstract describes mean ± SD, per-run values missing | 5 seeds 42–46 with fixed holdout; sample SD across initializations/resampling |
| Decision threshold | Not explicit | fixed 0.5, research classification only |
| Comparison | Literature comparisons with different tasks | Fit LR and RF on same balanced training rows, same untouched test |

The manuscript's description and 108-record balanced test cohort raise a specific concern about duplicate leakage if resampling preceded splitting. This is a risk inferred from the described order, not a finding based on recovered source code. The companion intentionally follows a different, leakage-safe protocol using train-only fitted preprocessing and resampling. See scikit-learn https://scikit-learn.org/stable/common_pitfalls.html and imbalanced-learn https://imbalanced-learn.org/stable/common_pitfalls.html. Since the evaluation cohort differs, numerical agreement with the manuscript is neither expected nor claimed.

Objective: average categorical cross entropy, L = −(1/N) Σ log p(y_i|x_i). Stable logits subtract their row maximum. Adam updates learned weights using bias-corrected first and second gradient moments. Validation loss determines early stopping and restored checkpoint; test labels never determine feature order, fit parameters, stopping or threshold. The plots use actual training and validation histories.

## 6. Evaluation and interpretability

Scores: accuracy, positive-class precision/recall/F1, specificity, macro-F1, balanced accuracy, AUROC, average precision, Brier score, class support and confusion matrix. Wilson 95% intervals for accuracy, sensitivity and specificity; stratified percentile bootstrap AUROC intervals. Per-seed matched comparisons use exact McNemar on discordant test errors and paired stratified bootstrap AUROC differences. These are exploratory with no multiplicity correction; repeated seeds reuse the same test set and are not independent samples. Confidence intervals are conditional on the cohort/split, not external generalization. Test threshold is not validated for clinical use. Oversampling changes training prevalence; softmax outputs are uncalibrated survey scores, not patient risk probabilities. Brier is recorded to reveal probabilistic error, not to establish calibration.

- Development-only PCA and t-SNE visualize exploratory feature space, not evidence that classes are necessarily nonlinear or clinically separable.
- Random forest impurity importance and Pearson correlations reproduce the idea of manuscript Figure 11; they are not direct CNN explanations and do not show causality.
- Validation permutation importance measures AUROC decrease for each feature of the frozen CNN over repeated permutations, adding model-specific investigation. Correlated features and unrealistic permuted combinations can affect this statistic; no causal conclusions.
- Stratified label support and uncertainty are especially important for the minority class.

### Paper-reported results (not independently reproduced)

| Item | Manuscript source |
|---|---:|
| Accuracy | 0.9630 |
| AUROC | 0.9907 |
| Positive-class precision | 1.0000 (Table 5) |
| Positive-class recall | 0.9259 (Table 5) |
| Positive-class F1 | 0.9615 (Table 5) |
| Macro-F1 | 0.9629 |
| Specificity | 1.0000 from Figure 10 |
| Test support | 108, 54 per stated class |
| Confusion matrix | TN=54, FP=0, FN=4, TP=50 as labeled |

The abstract uses other precision/F1 values (0.963 and 0.944), not matching Table 5 positive-class metrics; it also reports repeat-run results without per-run data or SD. The original source class mapping and independence of 108 rows need verification. A zero false-positive count on this small cohort is not proof of population-level perfect specificity or safe diagnosis. Do not copy the original metric values into generated results. The companion outputs only computed values, and synthetic outputs are not lung-cancer evidence.

## 7. Run completely offline

Python 3.11+ recommended. Install once from the internet or a trusted local wheelhouse. After acquisition, all model training, evaluation, statistical comparisons, checkpoints and figures run locally without external calls. The CPU-only implementation supports normal workstations. Thread limits may help predictable small-matrix performance on Linux/macOS; on Windows set environment variables using PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
# Fast compact synthetic demonstration (not the paper widths):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lungcnn.run --synthetic --compact-smoke --epochs 2 --seeds 42 --output runs/smoke
# Full Table-3 widths, tiny synthetic demonstration:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lungcnn.run --synthetic --epochs 1 --seeds 42 --synthetic-size 60 --bootstrap 10 --permutations 2 --output runs/full_width_demo
```

Offline installation after acquiring platform-compatible wheels:

```bash
python -m pip download -r requirements.txt -d wheelhouse
# securely transfer source and wheels to offline workstation
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
```

Full real-data experiment (only after verifying the actual Kaggle CSV, license, provenance and semantics; no data is bundled):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m lungcnn.run \
  --csv "data/survey lung cancer.csv" --output runs/local_benchmark \
  --seeds 42 43 44 45 46 --split-seed 42 --epochs 100 --batch-size 32 \
  --lr .001 --patience 12 --bootstrap 300 --permutations 10
```

Use a fresh output directory for each experiment. Runtime depends on hardware. Full model and compact mode are separate; compact mode is allowed only with synthetic data. Do not publish local raw data, row maps, individual predictions or trained weights until rights/privacy review. No API tokens are necessary. The full repository contains no original paper PDF or clinical data.

## 8. Repository and outputs

- lungcnn/data.py — schema, semantic encoding, duplicate check, split, training-only balancing, scaling.
- lungcnn/model.py — NumPy convolution, batch norm, max pool, GAP, dropout, dense layers, Adam and cross-entropy.
- lungcnn/train.py — early stopping and safe NPZ checkpoints (no pickle).
- lungcnn/evaluate.py — metrics, intervals, paired tests, permutation relevance.
- lungcnn/eda.py and plots.py — cohort audit, PCA/t-SNE, curves and interpretability figures.
- lungcnn/run.py — local end-to-end CLI; no network requests.
- tests/ — focused unit tests, analytic gradient checks, full model shapes and training step, checkpoint and integration.
- docs/ — source evidence, contributions, verification, technical limitations/references.
- configs/ and data/ — protocol metadata and input schema.
- CITATION.cff — citation metadata, retain all original authors.

| Output | Description |
|---|---|
| manifest.json | Dataset status, file checksum, raw and deduplicated counts, partition counts, settings and runtime versions |
| scaler.json | Fitting-only means and scales, feature order |
| local_split.csv, training_resample_local.csv | Local-only row identifiers and resampling trace |
| cohort_counts.png, development_embeddings.png, development_demography.csv | Exploratory, pre-model cohort and fitting-only plots/summaries |
| seed_N/history.csv, learning_curves.png | Model convergence per actual run |
| seed_N/cnn_weights.npz, shape_trace.json | Frozen state, shape diagnostics |
| seed_N/metrics.json, baseline_metrics.json, paired_comparisons.json | CNN and same-test baseline metrics, uncertainty, paired exploratory analysis |
| seed_N/test_predictions_local.csv, confusion.png, roc_pr.png | Local predictions and error/discrimination figures |
| seed_N/feature_importance.csv, importance.png | Model-specific validation permutation effects and RF/correlation proxies |
| seed_summary.csv, importance_all_seeds.csv | Actual run summaries; no SD for a single run |
| complete.json | Successful run marker |

## 9. Verification and limitations

The full-width convolutional forward/backward step and offline synthetic pipeline were executed during preparation; the complete test suite passed. These results establish software behavior only. Original training code, dataset snapshot, label encoding, split order, exact hyperparameters, checkpoints and per-run logs were not provided. No actual lung-cancer survey benchmark, external clinical validation, deployment or clinical diagnostic claim has been made. A scientifically defensible replication requires acquiring these records and addressing the manuscript's class-mapping, duplicate leakage, metric inconsistencies, small sample and cross-task comparison limitations. Consult [docs/VERIFICATION.md](docs/VERIFICATION.md) and [docs/PAPER_EVIDENCE.md](docs/PAPER_EVIDENCE.md).

## 10. Cite and acknowledge

Please cite the original study with all authors (verify preprint metadata), the Kaggle dataset version and the independent software release if one is created. This companion highlights Mahzabin Binte Rahman's documented experimental verification, literature analysis and result presentation, while preserving the full author team and accurate implementation provenance. No repository license or authorship claim for the new code is granted automatically. Select licensing with the authorized rights holders; do not redistribute restricted data or manuscript figures.
