# ITB-3004 Final Project · Kaggle challenge

**Draft for instructor review**

Choose any Kaggle competition or public Kaggle dataset that supports a supervised classification or regression task. Use a dataset you can access under its terms. If you pick a dataset without an existing challenge, define a prediction question and identify the target column. A Kaggle leaderboard entry is optional.

## What to do

1. Link the Kaggle source and explain the prediction task, target, who might use the result, and which metric you will use. Check the rules for data reuse and redistribution.
2. Explore the data and describe missing values, class imbalance or outliers where relevant. Choose and justify a split. Use a time-based or group-based split when the data demands it. Fit preprocessing and tuning on the training data only, using validation folds or a validation split to make choices. Keep an untouched test split for the final estimate. If Kaggle withholds test labels, create your own holdout from the labeled data.
3. Compare a simple baseline and at least one trained model on the same validation data. Document one deliberate improvement or tuning experiment. Evaluate the selected approach on the test split and explain at least one failure case or limitation.
4. Make your project reproducible. Include data access instructions, the environment or package versions, the commands or notebook order, and random seeds where applicable. Cite borrowed code, notebooks, and other assistance. Keep API keys, personal details, and restricted data out of GitHub.

## What to submit

Submit all project materials by **21 December 2026 at 23:59 (UTC+05:00)**. Keep your project in your own private GitHub repository and give the instructor access. Submit the repository URL and the exact commit SHA or a link to that commit through the instructor's announced submission channel. A repository link alone does not identify which version you submitted.

Your submitted commit should contain:

- A completed `PROJECT.md` with every heading filled. For an inapplicable field, write `N/A` and explain why.
- An executable notebook or scripts, plus a dependency file or equivalent environment specification.
- A results table and a relevant plot or error analysis. These can live in the notebook or the project report.
- A short defence deck or demo outline covering the task, split, baseline, result, and one limitation.

The instructor will announce the exam and defence schedule. The exam comes before the defence. For the defence, be ready to open your submitted commit, show how to reproduce a result, and explain a modelling decision and its trade-off.
