# Student Dropout and Academic Success Prediction

A machine learning project that predicts, after the first academic year, whether a university student will **drop out**, still be **enrolled**, or **graduate**. The goal is to help advisors find students who need support early.

This was a collaborative team project for the IT461 Practical Machine Learning course at King Saud University.

## Dataset

[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) from the UCI Machine Learning Repository (Realinho et al., CC BY 4.0).

- 4,424 students from a higher education institution in Portugal
- 36 features: personal and family background, enrollment, fees, 1st and 2nd semester results, and economic indicators
- 3 imbalanced classes: Graduate 49.9%, Dropout 32.1%, Enrolled 17.9%

![Class distribution](docs/class_distribution.png)

## Method

1. One-hot encoding for the category codes and scaling for the numeric features, inside a Pipeline to avoid data leakage
2. Stratified 80/20 train and test split
3. Logistic Regression, Decision Tree, SVM and Random Forest, tuned with GridSearchCV (5-fold cross-validation, macro F1)
4. Experiments to improve the Enrolled class: class weights, soft voting, SMOTENC and decision threshold tuning

## Results

Test set of 885 students:

| Model | CV macro F1 | Accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.714 | 73.7% | 0.701 |
| Decision Tree | 0.672 | 67.6% | 0.647 |
| SVM | 0.724 | 73.6% | 0.697 |
| Random Forest | 0.718 | 76.4% | 0.717 |
| Baseline (always Graduate) | - | 49.9% | 0.222 |
| **Final: SVM with Enrolled threshold** | 0.726 (out-of-fold) | **76.2%** | **0.715** |

The final model was chosen using the training data only. Its cross-validation gain over the plain SVM is very small, and Random Forest scores about the same on the test set.

![Confusion matrix of the final model](docs/confusion_matrix.png)

![ROC and precision-recall curves of the four models](docs/roc_pr_curves.png)

## Key findings

- The approved units and grades of the first year are the strongest predictors
- Only 68% of students who dropped out had paid their tuition fees, compared with 99% of graduates
- Enrolled is the hardest class to predict (F1 around 0.5)

![Top 10 features from Random Forest](docs/feature_importance.png)

## Limitations

- The data comes from one institution, so the model may not work the same elsewhere
- The prediction is only possible after the first year

## How to run

Open `student_dropout_prediction.ipynb` in Google Colab and choose Runtime, then Run all. The notebook downloads the dataset from UCI by itself. A full run takes about 20 to 30 minutes.

To run it on your computer:

```
pip install -r requirements.txt
jupyter notebook student_dropout_prediction.ipynb
```

## Report

[Full project report (PDF)](docs/project_report.pdf)

## My contribution

This was a team project, and the work was done collaboratively. My part:

- Wrote the dataset description: source, features and target variable
- Worked on the preprocessing pipeline: encoding, scaling and the stratified split
- Worked on exporting the trained models and the live prediction test
- Helped write the report
