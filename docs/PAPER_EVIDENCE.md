# Manuscript-to-code evidence ledger

Primary source: supplied manuscript, *Interpretable Deep Learning for Symptom-Based Lung Cancer Prediction Using a 1D CNN Framework*, 22 PDF pages, author contributions on PDF p. 20. Coauthor's website https://sh-arman.github.io/website/ lists Zenodo preprint, 2025 and links https://doi.org/10.5281/zenodo.17428159. A secondary research bibliography links https://doi.org/10.5281/zenodo.17428160. DOI landing pages were not accessible during verification. Confirm the cited record against the attached PDF; no journal publication or peer-review status has been established.

| Source section or figure | Reported contents | Implemented / qualification |
|---|---|---|
| Section 3.1 / Fig. 1 | symptom feature workflow | Mermaid diagram and offline CLI |
| Section 3.2 / Table 1 | 309 examples; 15 features | strict raw schema, explicit label mapping |
| Fig. 2 and text | 270 NO / 39 YES | discrepancy with commonly circulated survey CSV (270 YES/39 NO); verify exact dataset |
| Fig. 3 | Age and gender summary | fitting-only demographics; do not infer incidence from convenience sample |
| Figs. 4–5 | PCA first two components 34.17%; t-SNE overlap | development-only PCA/t-SNE; neither establishes nonlinear separability |
| Section 3.3 / Table 2 / Fig. 6 | standard scaler, minority duplication to 540, reshape and 80/20 split | split and deduplicate before scaling/resampling, retain test prevalence, original ordering ambiguous; balanced 108 support strongly raises leakage concern |
| Section 3.4 / Table 3 / Fig. 7 | Conv 128,128,256,256,512,256; kernel 3; BN, max pool, dropout 0.2; GAP; Dense 256,128,64,2 | exact layer widths/pool lengths; unspecified hidden activations and BN settings chosen; corrected parameter counts |
| Section 3.5 / Table 4 | Adam, epochs, batch size, LR, patience | exact numeric original settings absent; new independent defaults in README |
| Section 3.6 / Algorithm 1 | CE, Adam, early stopping | stable CE, analytic gradients, validation-loss early stopping with restored weights |
| Section 3.7 | accuracy, precision, recall, F1 | comprehensive metrics; class-specific and macro separated |
| Section 4.1 / Table 5 | accuracy .9630, macro-F1 .9629, AUROC .9907 | paper-only; do not copy results into files |
| Fig. 8 | ROC/PR curves | generated from actual local predictions; AP as separate metric |
| Fig. 9 | train/val learning curves | per-run actual curves; abstract repeats and Section 4 "cross-validation" not accompanied by fold or seed details |
| Fig. 10 | TN=54, FP=0, FN=4, TP=50 as labeled | use actual metrics and intervals; paper counts not new output |
| Fig. 11 | RF impurity and label correlation; allergy, difficulty swallowing, alcohol consumption prominent | RF/correlation fitting data, plus frozen CNN permutation relevance; not causal and not equivalent to CNN explanation |
| Section 4.2 / Table 6 | literature comparison | same-split LR/RF baseline comparison, no cross-task performance ranking |
| Section 4.3 | limited dataset, symptom-only inputs, hyperparameter sensitivity, limited explainability | explicit research limitations; independent benchmark not clinical validation |
| Section 5 / declarations | research/educational use; anonymized Kaggle source; no funding reported | preserve research-only purpose; new work must verify data rights and ethics independently |
| Author contributions | Mahzabin experimental verification, literature synthesis and result formatting | preserve genuine role and all coauthors' roles |

## Numerical consistency checks

Figure 10 test counts imply accuracy (54+50)/108 = .962963, sensitivity 50/54 = .925926, specificity 54/54=1, positive precision 50/50=1, positive F1 100/104=.961538 and negative F1 108/112=.964286, hence macro-F1 .962912. These explain Table 5 but not the abstract precision .963 and positive F1 .944. Abstract claims repeated results with mean ± SD; no individual seeds or reported SD values were supplied. If 540 was obtained by duplicating 309 original records, it does not contain 540 independent observations. The reported balanced test support is consistent with splitting after balancing, but without actual code this is a suspected risk, not an established leakage event.

Table 3 parameters: standard conv calculation differs from reported numbers for the 128→256, 256→256, 256→512 and 512→256 convolutions. The full reconstruction has 1,241,794 trainable parameters plus 2,304 running mean/variance values. Hidden activation ordering, exact initializer, BN momentum, optimizer seed(s), validation split and exact preprocessing not established; companion choices are documented.

## References and reading map

The manuscript cites the following works (DOIs as printed; individual papers have not all been independently checked). These are source bibliography pointers only, not assertions that they validate this method or support the reported cross-task superiority. Cite only relevant, verified studies in public documentation.
1. Zhou et al., global lung cancer burden and projections, https://doi.org/10.1016/j.canep.2024.102693
2. Zhou et al., household fine particulate pollution and lung cancer burden, https://doi.org/10.1016/j.jtho.2024.01.014
3. Wu et al., global burden trends, https://doi.org/10.1186/s13045-024-01640-8
4. Berg et al., air pollution and lung cancer, https://doi.org/10.1016/j.jtho.2023.05.024
5. Wankhade & Vigneshwari, hybrid deep learning, https://doi.org/10.1016/j.health.2023.100195
6. Ji et al., mortality epidemiology, https://doi.org/10.3390/healthcare11222920
7. Hussain et al., GLCM/ML image analysis, https://doi.org/10.3390/app12136517
8. Ozdemir et al., attention-enhanced InceptionNeXt, https://doi.org/10.1109/ACCESS.2025.3539122
9. Wahab Sait, deep learning lung cancer detection, https://doi.org/10.3390/app132212510
10. Saha et al., VER-Net transfer learning, https://doi.org/10.1186/s12880-024-01238-z
11. Sreeprada & Vedavathi, X-ray hybrid deep learning, https://doi.org/10.1016/j.procs.2023.12.054
12. Crasta et al., CT image analysis, https://doi.org/10.1016/j.health.2024.100316
13. Obayya et al., tuna swarm biomedical image analysis, https://doi.org/10.1109/ACCESS.2023.3309711
14. Alsheikhy et al., hybrid diagnostic computer vision, https://doi.org/10.3390/diagnostics13061174
15. Rudro et al., GallNet preprint, https://doi.org/10.21203/rs.3.rs-7625399/v1
16. Rudro et al., brain tumor SSL preprint, https://doi.org/10.21203/rs.3.rs-7725530/v1
17. Rudro et al., breast cancer SSL preprint, https://doi.org/10.21203/rs.3.rs-7812447/v1
18. Jillani SofTech, survey dataset, https://www.kaggle.com/datasets/jillanisofttech/lung-cancer-detection
19. Balasubramaniam et al., modified LeNet breast ultrasound, https://doi.org/10.3390/diagnostics13172746
20. Sangeetha et al., multimodal lung cancer classification, https://doi.org/10.1016/j.softx.2024.200068
21. Saha et al., Lung-AttNet federated learning, https://doi.org/10.1109/ACCESS.2025.3554744

References 19–20 as listed in the supplied bibliography do not correspond clearly to the YOLOv5 defect detection descriptions in Section 4.2/Table 6. Furthermore, object-detection mAP, imaging multiclass accuracy and binary symptom-survey accuracy cannot establish comparative clinical superiority. Resolve reference mismatches before reusing those statements.

## Additional verified technical resources
- Leakage prevention and training-only preprocessing: https://scikit-learn.org/stable/common_pitfalls.html
- Resampling leakage: https://imbalanced-learn.org/stable/common_pitfalls.html
- NCI screening evidence: https://www.cancer.gov/types/lung/hp/lung-screening-pdq
- Public secondary description of 309-row YES-majority variant: https://github.com/asyatanrivere/Lung-Cancer-Risk-Analysis-and-Prediction
- Adam algorithm: https://arxiv.org/abs/1412.6980
- Batch normalization: https://arxiv.org/abs/1502.03167
- Dropout: https://jmlr.org/papers/v15/srivastava14a.html

No claim of causality or clinical diagnosis can be established from these feature importance results. No original data or original manuscript graphics are distributed.
