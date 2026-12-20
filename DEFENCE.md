# Oral Defence & Live Demo Outline (A-Level)

**Project:** Leak-Free Corporate Bankruptcy Prediction on U.S. Public Companies (1999–2018) with a Controlled SMOTE Evaluation  
**Target Level:** A  
**Core Files:** [`Final.ipynb`](Final.ipynb) | [`PROJECT.md`](PROJECT.md) | [`requirements.txt`](requirements.txt)

---

## 1. Task, Data & Metric
- **Question:** Using 17 annual financial statement line items (`X1`–`X15`, `X17`, `X18`), can we flag U.S. public companies belonging to the bankruptcy (`failed`) class?
- **Intended User:** Corporate credit analysts and commercial lenders screening large portfolios (e.g., prioritizing the top 10% highest-risk firms for fundamental review).
- **Dataset:** 78,682 company-year rows across 8,971 NYSE/NASDAQ firms (1999–2018); **6.63%** `failed` (severe ~14:1 imbalance), 0 missing values, heavy-tailed accounting outliers retained, exact duplicate feature `X16` (`== X9`) dropped.
- **Primary Metric — PR-AUC (Average Precision, higher is better):** Under 6.63% prevalence, accuracy is trivial (`93.37%` for always predicting `alive`) and ROC-AUC can look optimistic. PR-AUC focuses directly on precision–recall trade-offs for the rare `failed` class (no-skill baseline $\approx 0.0663$). Secondary metrics: **ROC-AUC** and **Recall @ 0.5**.

---

## 2. Leakage Audit & Company-Disjoint Split
- **Critical Data Finding:** Every company carries a single persistent label across all its years (`0` companies switch between `alive` and `failed`).
  - A random split leaks company identities across train/test.
  - Even a chronological split (`<=2014` vs. `>=2015`) leaks **87.4%** of test companies into training.
- **Solution:** Company-disjoint **80/20 holdout** via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `company_name`, plus a matching **5-fold Group CV** strictly inside the 80% Dev set:
  - **Dev Set (5-Fold CV):** 62,940 rows (79.99%) | 7,177 companies | 6.63% failed
  - **Test Set (Untouched):** 15,742 rows (20.01%) | 1,794 companies | 6.66% failed
- **Programmatic Guards (shown in `Final.ipynb`, Section 3):** `assert` checks guarantee 0 company overlap across Dev/Test and all 5 CV folds, exclude metadata (`company_name`, `year`, `status_label`, `target`), and wrap `RobustScaler` and `SMOTE` strictly inside fold pipelines.

---

## 3. Baseline, Model Comparison & Controlled Tuning (5-Fold Group CV)
| Model / Setting | PR-AUC Mean ± Std | ROC-AUC Mean | Recall @ 0.5 |
| :--- | :---: | :---: | :---: |
| **1. Dummy Baseline (`most_frequent`)** | `0.0662 ± 0.0082` | `0.5000` | `0.0000` |
| **2. Logistic Regression (`RobustScaler` Pipeline)** | `0.1361 ± 0.0135` | `0.6679` | `0.0051` |
| **3. LightGBM (Default, Unlimited Depth)** | `0.1570 ± 0.0215` | `0.7024` | `0.0176` |
| **4. LightGBM (`max_depth=9`)** | `0.1573 ± 0.0198` | `0.7015` | `0.0153` |
| **5. LightGBM (`max_depth=7`)** | `0.1601 ± 0.0211` | `0.7032` | `0.0174` |
| **6. LightGBM (`max_depth=5`)** | `0.1627 ± 0.0236` | `0.7012` | `0.0162` |
| **7. LightGBM (`max_depth=3`) — Winner** | **`0.1644 ± 0.0208`** | `0.7009` | `0.0106` |

- **Key Modelling Decision & Trade-Off:** Restricting tree complexity (`max_depth=3`, holding all other parameters and folds fixed) monotonically improved PR-AUC (**+0.0074** over unlimited depth, **2.48×** baseline) because shallower trees avoid memorizing training-company quirks that fail to transfer to unseen firms.
- **Persistent Bottleneck:** Even for the winning model, Recall at threshold `0.5` is only `0.0106` due to severe class imbalance—motivating our A-level SMOTE experiment.

---

## 4. A-Level Paper Presentation: SMOTE (Chawla et al., 2002)
- **Paper:** Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. *JAIR*, 16, 321–357.
- **Research Question & Method:** Under heavy class imbalance, random oversampling overfits by duplicating minority rows. SMOTE instead generates synthetic minority examples by interpolating between each minority point and its $k$ nearest minority neighbors.
- **Key Finding & Limitation:** Improved minority recall and ROC performance on C4.5, Ripper, and Naive Bayes, but Euclidean interpolation in noisy/overlapping feature spaces can create unrealistic synthetic points that increase false positives and hurt precision (PR-AUC).
- **Implemented Idea & Hypothesis (`Final.ipynb`, Section 5):** Applied `SMOTE(sampling_strategy=0.3, k_neighbors=5, random_state=42)` strictly inside each training fold via `ImbPipeline` with `LightGBM (max_depth=3)`. Expected a large **Recall** gain at 0.5 while testing whether **PR-AUC** improves or degrades.

### Controlled A/B Test & 50% Data-Scarcity Robustness Check
| Experiment Regime | Variant | PR-AUC Mean ± Std | ROC-AUC | Recall @ 0.5 | Folds Won (PR-AUC) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Full Dev (100% Companies)** | A. No SMOTE (Control) | **`0.1644 ± 0.0208`** | **`0.7009`** | `0.0106` | **5 / 5** |
| **Full Dev (100% Companies)** | B. + SMOTE (0.3) | `0.1483 ± 0.0200` | `0.6848` | **`0.1173`** | 0 / 5 |
| **Stress Test (50% Train Companies)** | A. No SMOTE (Control) | **`0.1460 ± 0.0227`** | **`0.6737`** | `0.0110` | **4 / 5** |
| **Stress Test (50% Train Companies)** | B. + SMOTE (0.3) | `0.1396 ± 0.0219` | `0.6641` | **`0.1131`** | 1 / 5 |

- **Agreement vs. Divergence:**
  - **Agrees:** SMOTE shifted the decision boundary strongly, lifting minority Recall **11×** on full data and **10×** under 50% scarcity.
  - **Differs:** SMOTE degraded PR-AUC (`-0.0161` full; `-0.0064` under scarcity) and ROC-AUC on LightGBM. Interpolating across unscaled, heavy-tailed accounting figures spanning micro-caps to mega-caps likely generates unrealistic balance sheets. Notably, the PR-AUC penalty shrank by more than half under scarcity, but clean LightGBM still won.
- **Selection:** Rejected SMOTE; selected **`LightGBM (max_depth=3, no SMOTE)`** for final Test evaluation.

---

## 5. Final Untouched Test Result & Error Analysis (`Final.ipynb`, Section 6)
- **Untouched 20% Test Set (`1,794` unseen companies, `15,742` rows):**
  - **PR-AUC = `0.1468`** (**2.20×** no-skill baseline `0.0666`; within 1 SD of CV `0.1644 ± 0.0208`)
  - **ROC-AUC = `0.6992`** (closely matches CV `0.7009` — confirms zero leakage)
  - **Practical Operating Point:** Flagging the **top 10% highest-risk firms** captures **25.45%** of bankruptcies at **16.95%** precision (**2.55×** lift), vs. `0.0067` recall at threshold `0.5`.
- **Subgroup Error Comparison (with sample sizes `n`):**
  - **Time Era:** Late `2009–2018` (`n = 6,855`, PR-AUC `0.2404`, ROC-AUC `0.7806`) substantially outperforms Early `1999–2008` (`n = 8,887`, PR-AUC `0.1350`, ROC-AUC `0.6610`), reflecting macro shocks and early-year label horizon noise.
  - **Firm Size (`X10` Total Assets vs. Dev Median):** Larger firms (`n = 7,530`, PR-AUC `0.1852`, ROC-AUC `0.7524`) outperform Smaller firms (`n = 8,212`, PR-AUC `0.1041`, ROC-AUC `0.6435`), where sudden liquidity shocks dominate.
- **Concrete Failure Cases & Main Limitation:**
  - **False Negative (`C_333`, 2003, `target=1`, `p=0.0125`):** Profitable (`X6 = 1,145.59`) with strong asset coverage (`X10 = 28,352.69` vs. `X17 = 12,740.39`). Persistent company-level labels tag healthy early years as `failed`, making them indistinguishable from surviving firms.
  - **False Positive (`C_6290`, 2007, `target=0`, `p=0.6041`):** Deeply insolvent on paper (`X6 = -3,065`, `X15 = -16,209`, `X17 = 26,976 > X10 = 13,667`), yet survived—showing static annual financials miss external refinancing or restructuring.

---

## 6. Live Demo Walkthrough (2–3 Minutes)
1. Open the submitted commit on GitHub and show `PROJECT.md`, `requirements.txt`, and `Final.ipynb`.
2. Scroll to **Section 3 (`Final.ipynb`)**: point out the `assert` leakage checks and `split_summary` table (0 company overlap).
3. Scroll to **Section 4 & Section 5**: show the `max_depth` monotonic PR-AUC table (`0.1644` at `depth=3`), the `ImbPipeline` SMOTE setup, and both the full A/B table and 50% scarcity table.
4. Scroll to **Section 6**: show the Test PR curve + CV-vs-Test bar chart, the Era/Size subgroup tables, and the `C_333` / `C_6290` failure cases.
5. State reproduction command: `pip install -r requirements.txt` $\rightarrow$ place Kaggle CSV in working directory $\rightarrow$ run `Final.ipynb` top-to-bottom (`seed = 42`).
