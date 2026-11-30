# Phishing Website Detector

Classifies web pages as phishing or legitimate from structural and technical features of the URL and the page. A tuned gradient boosting model is saved with joblib and served through a small Flask app.

**Task:** binary classification · **Data:** [Web page phishing detection](https://data.mendeley.com/datasets/c2gw7fy2j4/3) (Hannousse & Yahiouche, 2021), 11,430 URLs, 87 features, exactly 50/50 phishing and legitimate · **Stack:** pandas, scikit-learn, Flask, joblib

## Approach

1. **Task spec** (`tz.ipynb`): goal, business context (browser extensions, anti-phishing filters), target encoding (1 = phishing, 0 = legitimate).
2. **EDA and cleaning** (`analysis.ipynb`): missing values, duplicates, types, class balance; `url` text dropped; target encoded.
3. **Feature selection:** union of top features by correlation with the target and by mutual information → 81 features (`df_clean`), compared against all features (`df_pristine`).
4. **Model comparison** (`ml_test.ipynb`): decision tree, random forest and gradient boosting, 5-fold stratified cross-validation on both feature sets.
5. **Tuning** (`ml_learning.ipynb`): `GradientBoostingClassifier` with `GridSearchCV` (64 parameter combinations × 5 stratified folds = 320 fits), a train-vs-validation gap check for overfitting, then evaluation on a 20% hold-out set.
6. **Serving** (`app/main.py`): Flask app that loads the saved model and returns a prediction with its probability.

## Results

Cross-validated comparison (5-fold, stratified):

| Model | Features | Accuracy | ROC-AUC |
|---|---|---|---|
| Decision tree | all / selected | 0.93 / 0.93 | 0.97 / 0.97 |
| Random forest | all / selected | 0.94 / 0.94 | 0.98 / 0.98 |
| Gradient boosting | all / selected | **0.96 / 0.96** | **0.99 / 0.99** |

Tuned gradient boosting on the hold-out set (2,286 pages): **accuracy 0.97**, precision and recall 0.97 for both classes. The feature selection kept performance unchanged, so the model runs on the smaller set.

![Confusion matrix](results/ml/graphic/confusion_matrix.png)

## Known limitations

- The web app is a demo: it scores a random row from the cleaned dataset rather than extracting features from a URL the user types in. Real-time use would need the feature-extraction scripts published with the dataset.
- Some of the strongest features come from external services (search-engine indexing, page rank), which are slow to query at runtime.
- The grid search optimizes accuracy; on a production system the threshold would be set from the cost of a missed phishing page versus a false alarm.

## How to run

1. Download `dataset_phishing.csv` from [Mendeley Data](https://data.mendeley.com/datasets/c2gw7fy2j4/3) into `data/`.
2. `pip install -r requirements.txt`
3. Run `analysis.ipynb` (creates `results/clean_data/`), then `ml_test.ipynb` and `ml_learning.ipynb`.
4. Serve the model: `cd app` then `python main.py`, and open http://127.0.0.1:5000

## Structure

```text
├── tz.ipynb             # task specification
├── analysis.ipynb       # EDA, cleaning, feature selection
├── ml_test.ipynb        # model comparison (DT / RF / GB)
├── ml_learning.ipynb    # GridSearchCV tuning, final model
├── app/                 # Flask app and templates
├── data/                # put dataset_phishing.csv here
└── results/             # charts, metrics, saved model
```
