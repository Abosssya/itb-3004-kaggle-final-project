# Project report

## Submission details

- Project title: Corporate Bankruptcy Prediction on U.S. Public Companies (1999–2018) with a Controlled SMOTE Evaluation
- Target level (A, B, or D): A
- Kaggle competition or dataset URL: https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset
- Repository URL: https://github.com/Abosssya/itb-3004-kaggle-final-project

Follow the submission steps in [README.md](README.md).

## Prediction task and data

- **Prediction question:** Given 17 annual financial statement line items for a U.S. public company, can we predict whether the company belongs to the bankruptcy (`failed`) class?
- **Intended use & users:** Designed as an early-warning credit risk screening tool for corporate credit analysts, commercial lenders, and distressed-debt investors to prioritize high-risk firms for deeper fundamental due diligence (e.g., reviewing the top 10% highest-risk firms).
- **Target:** Binary classification derived from `status_label`, encoded as `target = 1` (`failed`) and `target = 0` (`alive`). The dataset exhibits severe class imbalance: **6.63%** `failed` (5,220 rows) vs. **93.37%** `alive` (73,462 rows).
- **Unit of observation:** One company-year financial record. The dataset contains **78,682 rows** covering **8,971 unique companies** listed on NYSE/NASDAQ from **1999 to 2018**, with 18 raw numeric accounting features (`X1`–`X18`) plus metadata (`company_name`, `year`, `status_label`).
- **Source terms & data access:** Public Kaggle dataset (US Company Bankruptcy Prediction Dataset). Per repository and dataset redistribution rules, the raw CSV is excluded from GitHub via `.gitignore`. To obtain the data, download the CSV directly from the Kaggle dataset URL above (subject to Kaggle's terms of use and the dataset's license) and place it in your local working directory or Colab runtime before running [`Final.ipynb`](Final.ipynb).

## Data preparation and split

- **Exact feature redundancy:** Exploratory audit showed `X16` (Total Revenue) is 100% identical to `X9` (Net Sales) (`max(|X9 - X16|) = 0.0`). We dropped `X16` to remove exact collinearity, leaving **17 numeric features** (`X1`–`X15`, `X17`, `X18`).
- **Missing values & duplicates:** Zero missing values (`0`), zero exact duplicate rows, and zero duplicate `(company_name, year)` pairs were found, so no imputation or deduplication was required.
- **Heavy-tailed outliers:** Between 14% and 23% of observations fall outside `1.5 × IQR` (notably Retained Earnings `X15` and Net Income `X6`). Outliers were retained because extreme losses and leverage are genuine bankruptcy signals; scale sensitivity in Logistic Regression is handled using `RobustScaler` fit strictly inside each training fold.
- **Persistent company labels (leakage hazard):** Every company in the dataset carries a single persistent label across all its observed years (`0` companies switch between `alive` and `failed`). Consequently, both random row splits and naive chronological splits (`<=2014` vs. `>=2015`, which leaks **87.4%** of test companies into training) allow models to memorize company identities rather than generalize to unseen firms.

To prevent entity leakage, we used a **company-disjoint 80/20 holdout** via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `company_name` and stratified on `target`. All model comparison, tuning, and research experiments were performed using a matching **5-fold `StratifiedGroupKFold`** strictly on the 80% Development set:

| Split | Rows | Share (%) | Unique Companies | Failed Rows | Failed Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dev Set (5-Fold CV)** | 62,940 | 79.99% | 7,177 | 4,171 | 6.63% |
| **Test Set (Untouched)** | 15,742 | 20.01% | 1,794 | 1,049 | 6.66% |

### Leakage guards
- **Programmatic zero-overlap checks:** `assert` statements in [`Final.ipynb`](Final.ipynb) verify 0 shared companies between Dev and Test and across every train/validation pair in all 5 CV folds.
- **Metadata exclusion:** `assert` checks verify that `company_name`, `status_label`, `year`, and `target` are never included in the modeling feature matrix (`year` is used only for post-hoc error analysis).
- **Fold-only fitting & untouched test holdout:** All scaling (`RobustScaler`) and oversampling (`SMOTE`) are wrapped inside `Pipeline` / `ImbPipeline` so statistics and synthetic samples are computed only on each training fold. The 20% Test set remained untouched until final evaluation of the single selected model.

## Metric, baseline, and experiments

- **Primary metric — PR-AUC (Average Precision), higher is better:** Under severe class imbalance (6.63% positive class), accuracy is misleading (predicting `alive` everywhere yields 93.37% accuracy), and ROC-AUC can appear optimistic because true negatives dominate the false-positive rate. PR-AUC directly evaluates precision–recall trade-offs on the rare `failed` class (no-skill baseline $\approx 0.0663$).
- **Secondary metrics:** **ROC-AUC** (overall ranking ability, higher is better) and **Recall at threshold 0.5** (sensitivity to bankruptcies, higher is better).

### Model family comparison (5-fold company-disjoint CV)
All models were evaluated on identical folds and features:

| Model | PR-AUC Mean | PR-AUC Std | ROC-AUC Mean | ROC-AUC Std | Recall (0.5) | Per-Fold PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Dummy Baseline (`most_frequent`)** | 0.0662 | 0.0082 | 0.5000 | 0.0000 | 0.0000 | `[0.057, 0.068, 0.0803, 0.0592, 0.0666]` |
| **2. Logistic Regression (`RobustScaler` Pipeline)** | 0.1361 | 0.0135 | 0.6679 | 0.0285 | 0.0051 | `[0.1284, 0.1543, 0.1444, 0.115, 0.1387]` |
| **3. LightGBM (Default: `n_estimators=200, lr=0.05`)** | 0.1570 | 0.0215 | 0.7024 | 0.0207 | 0.0176 | `[0.1432, 0.1692, 0.1893, 0.1568, 0.1265]` |

LightGBM outperformed both the Dummy Baseline (**2.37×** PR-AUC) and Logistic Regression (**+0.0209** PR-AUC, beating it on 4 of 5 folds) because tree splits capture nonlinear interactions across accounting ratios and balance-sheet items.

### Controlled hyperparameter tuning (`max_depth`, all else fixed)
Holding all folds and parameters constant (`n_estimators=200`, `learning_rate=0.05`, `random_state=42`), we varied LightGBM `max_depth` across `[3, 5, 7, 9]`:

| Setting | PR-AUC Mean | PR-AUC Std | ROC-AUC Mean | ROC-AUC Std | Recall (0.5) | Per-Fold PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`LightGBM (max_depth=3)` (Selected)** | **0.1644** | **0.0208** | 0.7009 | 0.0191 | 0.0106 | `[0.1485, 0.1884, 0.19, 0.1549, 0.1402]` |
| `LightGBM (max_depth=5)` | 0.1627 | 0.0236 | 0.7012 | 0.0243 | 0.0162 | `[0.1468, 0.1846, 0.1905, 0.1649, 0.1268]` |
| `LightGBM (max_depth=7)` | 0.1601 | 0.0211 | 0.7032 | 0.0231 | 0.0174 | `[0.1475, 0.1824, 0.1843, 0.1578, 0.1286]` |
| `LightGBM (max_depth=9)` | 0.1573 | 0.0198 | 0.7015 | 0.0211 | 0.0153 | `[0.1501, 0.1659, 0.1881, 0.1551, 0.1275]` |

- **Variance & selection:** Across folds, PR-AUC varies by roughly `±0.020`–`0.024` (with Fold 5 consistently the hardest and Fold 3 the strongest). Restricting tree depth monotonically improved PR-AUC from `0.1570` (unlimited) and `0.1573` (`max_depth=9`) to **`0.1644`** at **`max_depth=3`** by limiting overfitting to training-company quirks. Combining this with the SMOTE experiment below (where SMOTE degraded PR-AUC), we selected **`LightGBM (max_depth=3, no SMOTE)`** as the single final model.

## Final result and limitations

### Untouched Test set evaluation
The selected `LightGBM (max_depth=3, no SMOTE)` model was refit once on the full 80% Development set (`62,940` rows) and evaluated once on the untouched 20% company-disjoint Test set (`15,742` rows, `1,794` unseen companies). The supporting Precision-Recall curve and CV-vs-Test bar chart are rendered in Section 6 of [`Final.ipynb`](Final.ipynb).

| Evaluation Set | PR-AUC | ROC-AUC | Recall @ 0.5 | Precision @ 0.5 | Recall @ Top-10% Risk | Precision @ Top-10% Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Untouched Test Set (20%)** | **0.1468** | **0.6992** | 0.0067 | 0.3889 | 0.2545 | 0.1695 |

- **Generalization:** Test PR-AUC (`0.1468`, **2.20×** the `0.0666` no-skill baseline) falls within 1 standard deviation of CV (`0.1644 ± 0.0208`), and Test ROC-AUC (`0.6992`) closely matches CV (`0.7009`), confirming the pipeline is leak-free. Because severe imbalance suppresses predicted probabilities below `0.5`, a practical **top-10% risk alert** captures **25.45%** of bankruptcies at **16.95%** precision (**2.55×** lift).
- **Kaggle leaderboard link:** `N/A` — this project uses a public Kaggle dataset without an active competition leaderboard.

### Subgroup error analysis (B/A level)
We compared Test performance across two meaningful subgroups (Firm Size threshold computed strictly on the Development set median of `X10` Total Assets):

**1. By Time Era (`year`)**

| Subgroup | Sample Size (`n`) | Failed Rows | Failed Rate (%) | PR-AUC | ROC-AUC | Mean Pred Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early (1999–2008)** | 8,887 | 766 | 8.62% | 0.1350 | 0.6610 | 0.0693 |
| **Late (2009–2018)** | 6,855 | 283 | 4.13% | 0.2404 | 0.7806 | 0.0651 |

**2. By Firm Size (`X10` Total Assets vs. Dev Median)**

| Subgroup | Sample Size (`n`) | Failed Rows | Failed Rate (%) | PR-AUC | ROC-AUC | Mean Pred Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Larger Firms (`X10 > Dev Median`)** | 7,530 | 488 | 6.48% | 0.1852 | 0.7524 | 0.0668 |
| **Smaller Firms (`X10 <= Dev Median`)** | 8,212 | 561 | 6.83% | 0.1041 | 0.6435 | 0.0681 |

- **What the comparisons reveal:** Predictive power is substantially stronger in **2009–2018** (`PR-AUC = 0.2404`, `ROC-AUC = 0.7806`) than in **1999–2008** (`0.1350` / `0.6610`), likely reflecting dot-com/2008 macro shocks and long-horizon labeling noise in early years. **Larger firms** (`0.1852` PR-AUC) are also much more predictable than **smaller firms** (`0.1041` PR-AUC), where sudden liquidity shocks and volatile reporting dominate.

### Concrete failure cases & limitations
- **False Negative (`C_333`, year 2003 — `target = 1`, `pred_prob = 0.0125`):** Reported strong Net Income (`X6 = 1,145.59`) and `$28,352.69M` in Total Assets (`X10`) vs. `$12,740.39M` in Total Liabilities (`X17`). Because this dataset applies a persistent company-level label to *all* historical years of an eventually bankrupt firm, healthy early years look identical to surviving companies.
- **False Positive (`C_6290`, year 2007 — `target = 0`, `pred_prob = 0.6041`):** Showed severe book insolvency (`X6 = -3,065.00`, Retained Earnings `X15 = -16,209.00`, Total Liabilities `X17 = 26,976.00` nearly double Total Assets `X10 = 13,667.00`), yet survived—demonstrating that static annual statements cannot observe external refinancing, debt restructuring, or equity infusions.
- **Key limitation:** Raw dollar-level accounting features without industry sector, macroeconomic indicators, or multi-year trend features (e.g., year-over-year revenue/leverage changes) cap single-year predictive accuracy.

## Reproduction steps

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Abosssya/itb-3004-kaggle-final-project.git](https://github.com/Abosssya/itb-3004-kaggle-final-project.git)
   cd itb-3004-kaggle-final-project
Install dependencies: Python 3.10+ (tested in Google Colab, Python 3.13). Install pinned packages from requirements.txt:
Bash
pip install -r requirements.txt

Obtain and place data: Download the dataset CSV from the Kaggle URL listed in Submission details and place it in the same working directory as Final.ipynb (updating the file path in Cell 1 if needed).

Run order & determinism: Open Final.ipynb and execute all cells strictly from top to bottom (Sections 1–6). Global random seed is pinned to seed = 42 across data splitting (StratifiedGroupKFold), Logistic Regression, LightGBM, SMOTE, and the 50% company-subsampling stress test.

## Sources and assistance
https://www.geeksforgeeks.org/ , helped with the understanding the concepts used in notebook
1) Dataset: U.S. Company Bankruptcy Prediction Dataset (1999–2018) on Kaggle
2) Libraries: numpy, pandas, scikit-learn, lightgbm, imbalanced-learn (SMOTE, ImbPipeline), and matplotlib (versions pinned in requirements.txt).
3) Research Paper: SMOTE: Synthetic Minority Over-sampling Technique
## Defence materials

Link your deck or demo outline within the repository : https://github.com/Abosssya/itb-3004-kaggle-final-project/blob/main/DEFENCE.md

## Related machine learning paper (A level)

Citation & link: Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research (JAIR), 16, 321–357. https://www.jair.org/index.php/jair/article/view/10302 (DOI: https://doi.org/10.1613/jair.953)

Research question: How can supervised classifiers improve minority-class detection on severely imbalanced datasets without simply overfitting via random row duplication?

Main method: Instead of duplicating minority examples, SMOTE generates synthetic minority samples by interpolating along the line segments connecting each minority instance to its $k$ nearest minority neighbors in feature space.

Key finding & limitation: Chawla et al. demonstrated that SMOTE expands minority decision regions and improves minority recall and ROC performance on C4.5, Ripper, and Naive Bayes classifiers. A known limitation is that Euclidean interpolation across noisy, high-variance, or overlapping feature spaces can generate unrealistic synthetic points that inflate false positives and degrade precision (PR-AUC), especially with modern gradient-boosted trees.

Implemented idea & hypothesis: In Section 5 of Final.ipynb, we wrapped SMOTE(sampling_strategy=0.3, k_neighbors=5, random_state=42) strictly inside an imblearn.pipeline.Pipeline with our winning LightGBM (max_depth=3) so synthetic points are generated only inside each training fold. Hypothesis: SMOTE will substantially increase minority-class Recall at the 0.5 threshold, while testing whether PR-AUC improves or degrades due to synthetic overlap in raw financial statement space.

Robustness check (50% training companies per fold — data scarcity stress test)
To test whether SMOTE's effect changes when real minority examples are scarcer, we randomly retained only 50% of unique training companies inside each fold (rng_seed=42) while keeping validation folds 100% intact:

Variant (50% Training Companies),PR-AUC Mean,PR-AUC Std,ROC-AUC Mean,ROC-AUC Std,Recall (0.5),Per-Fold PR-AUC
A. Control: LightGBM (max_depth=3) (No SMOTE),0.1460, 0.0227, 0.6737, 0.0314, 0.0110, "[0.1425, 0.1495, 0.1865, 0.1325, 0.1191]"
B. Treatment: LightGBM (max_depth=3) + SMOTE (0.3), 0.1396, 0.0219, 0.6641, 0.0301, 0.1131, "[0.1317, 0.1517, 0.1748, 0.1291, 0.1108]"

### Agreement & divergence with Chawla et al. (2002)
1) Where our results agree: SMOTE strongly shifted the decision boundary toward the minority class, increasing Recall by 11× on full data (0.0106 → 0.1173) and 10× under 50% company scarcity (0.0110 → 0.1131).

2) Where our results differ: Unlike Chawla et al.'s ROC gains on older classifiers, SMOTE degraded both PR-AUC (-0.0161, worse on 5/5 folds) and ROC-AUC (-0.0161) on full data with LightGBM. Under 50% scarcity, Control still beat SMOTE on 4/5 folds (0.1460 vs. 0.1396), though the PR-AUC penalty narrowed by more than half (-0.0161 → -0.0064).

3) Interpretation: In unscaled, heavy-tailed corporate accounting data spanning micro-caps to mega-caps, Euclidean k-NN interpolation between distressed firms likely generates unrealistic synthetic balance sheets that add false positives and weaken LightGBM's ranking precision. Under our PR-AUC objective, tuning the decision threshold on well-calibrated probabilities (e.g., top-10% risk screening) is preferable to synthetic oversampling.
