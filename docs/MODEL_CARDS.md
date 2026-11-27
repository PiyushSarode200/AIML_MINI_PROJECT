# Model Cards & Scientific Evaluation Summary

## 1. Benchmark & Evaluation Protocol
- **Dataset**: UCI *Predict Students' Dropout and Academic Success* (`dataset/data.csv`, SHA256 `3ef126de5cefff26...`, $N = 4,424$ students, 36 input features, 0 missing cells, 0 duplicates).
- **Split Strategy**: Single locked Stratified 80:20 Holdout Split ($N_{\text{train}} = 3,539$, $N_{\text{test}} = 885$, `random_state=42`). All hyperparameter searches, feature engineering ablations, and class-weight comparisons were run strictly inside 5-Fold Stratified Cross-Validation on $N_{\text{train}}$.
- **Target Classes**: `Dropout` (32.12%), `Enrolled` (17.95%), `Graduate` (49.93%).

---

## 2. Stage A: Admission / Enrollment Model Card (`admission`, 24 features)
- **Active Approved Model**: `Random Forest` (selected by highest 5-fold CV Macro-F1; `Soft Voting Ensemble` achieves 63.28% Acc).
- **Inputs Permitted**: Strictly admission-time demographic, prior qualification, application pathway, financial registration, and macro-economic indicators. Zero semester 1 or semester 2 variables.
- **Verified Holdout Metrics ($N = 885$)**:
  - **Random Forest**: Accuracy **61.13%**, Balanced Accuracy **55.70%**, Macro F1 **55.64%**, Dropout Recall **61.97%**, Dropout Precision **62.41%**, Brier Score **0.1556**, ECE **0.0385**.
  - **Gradient Boosting**: Accuracy **63.62%**, Dropout Recall **60.56%**, ECE **0.0164**.
  - **Academic Rule Baseline**: Accuracy **59.10%**, Macro F1 **40.26%**, Dropout Recall **40.14%**.
  - **Dummy Majority Baseline**: Accuracy **49.94%**, Macro F1 **22.21%**, Dropout Recall **0.00%**.
- **Intended Use**: Preliminary orientation and transition advising triage at Day 0 enrollment.

---

## 3. Stage B: End of 1st Semester Model Card (`semester_1`, 30 features + 9 engineered)
- **Active Approved Model**: `Logistic Regression` (Scaled numeric + `min_frequency=10` OneHotEncoded nominals + `class_weight='balanced'`).
- **Verified Holdout Metrics ($N = 885$)**:
  - **Logistic Regression**: Accuracy **72.09%**, Balanced Accuracy **69.15%**, Macro F1 **68.12%**, Dropout Recall **67.25%**, Dropout Precision **79.58%**, Brier **0.1077**, ECE **0.0213**.
  - **Extra Trees**: Accuracy **75.03%**, Dropout Recall **75.00%**, Macro F1 **65.38%**.
  - **Stacking Ensemble (OOF)**: Accuracy **74.24%**, Macro F1 **67.05%**, Dropout Recall **72.54%**.
  - **Academic Rule Baseline**: Accuracy **65.20%**, Macro F1 **61.40%**.
- **Resolved-Outcomes-Only Diagnostic** (excluding censored `Enrolled`): **74.52%** accuracy.

---

## 4. Stage C: End of 2nd Semester Model Card (`semester_2`, 36 features + 19 engineered)
- **Active Approved Model**: `Soft Voting Ensemble` (HistGradientBoosting + Random Forest + Extra Trees + Logistic Regression).
- **Verified Holdout Metrics ($N = 885$)**:
  - **Soft Voting Ensemble**: Accuracy **76.95%**, Balanced Accuracy **70.95%**, Macro F1 **71.23%**, Dropout Recall **74.30%**, Dropout Precision **82.10%**, Dropout ROC-AUC **0.9142**, PR-AUC **0.8769**, Brier **0.0971**, ECE **0.0248**.
  - **Extra Trees**: Accuracy **78.42%**, Macro F1 **70.45%**, Dropout Recall **77.46%**.
  - **Stacking Ensemble (OOF)**: Accuracy **77.18%**, Macro F1 **70.46%**, Dropout Recall **75.00%**, ROC-AUC **0.9177**, **ECE 0.0142**.
  - **Random Forest (Balanced)**: Accuracy **76.27%**, Balanced Accuracy **71.62%**, **Macro F1 71.50%**, Dropout Precision **83.27%**.
  - **Logistic Regression**: Accuracy **73.79%**, Balanced Accuracy **71.35%**, Macro F1 **70.00%**.
  - **Decision Tree**: Accuracy **73.56%**, Macro F1 **66.90%**.
  - **Weka K-Star ($K^*$)**: Accuracy **65.20%**, Macro F1 **56.97%**, Dropout Recall **52.50%** (genuine test evaluation; replaces prior invalid 100% training leak).
- **Resolved-Outcomes-Only Diagnostic** (excluding censored `Enrolled`): **82.78%** accuracy.

---

## 5. Calibrated Binary Dropout Risk & Threshold Tradeoffs (`semester_2`)
- **Calibration**: Sigmoid Platt scaling on `HistGradientBoostingClassifier` improved Brier score from `0.0986` to **`0.0977`**.
- **Configurable Threshold Analysis**:
  - `moderate_risk = 0.30`: Flags **36.27%** of cohort $\rightarrow$ **82.39% Dropout Recall**, **72.90% Precision**.
  - `high_risk = 0.50`: Flags **28.14%** of cohort $\rightarrow$ **73.94% Dropout Recall**, **84.34% Precision**.

---

## 6. Subgroup Fairness Audit & Limitations (`semester_2` Active Model)
- **Gender**: Female ($N=570$) Accuracy **78.95%**, Dropout Recall **75.54%**, FPR **6.96%**; Male ($N=315$) Accuracy **73.33%**, Dropout Recall **73.10%**, FPR **9.41%**.
- **Age Bracket**: Traditional ($\le 21$, $N=557$) Dropout Recall **61.90%** (actual dropout rate 22.62%); Mature ($>21$, $N=328$) Dropout Recall **84.18%** (actual dropout rate 48.17%).
- **Scholarship Holder**: Scholars ($N=205$, base dropout rate 9.27%) exhibit lower Dropout Recall (**57.89%**) due to class rarity; advisors should not rely blindly on low risk scores for scholarship students facing sudden academic distress.
- **Ethical Mandate**: Outputs represent statistical correlations, not causal proof, and must never drive automated admission, grading, financial aid, or disciplinary decisions.
