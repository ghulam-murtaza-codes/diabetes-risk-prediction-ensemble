# Diabetes Risk Prediction with Ensemble Machine Learning

A three-class screening prototype that classifies people as **Non-Diabetic**, **Pre-Diabetic** or **Diabetic** from 21 self-reported health indicators. Five ensemble models are trained and compared on the CDC BRFSS 2015 survey, and the best one is served through an interactive Streamlit web app that shows class probabilities and basic health recommendations.

![Python](https://img.shields.io/badge/Python-3.9-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ensemble-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
![License](https://img.shields.io/badge/License-MIT-green)

This started as a university Machine Learning assignment (BSCS, 6th semester) and I turned it into a full pipeline: EDA, preprocessing, imbalance handling, model comparison and deployment.

## Screenshots & Visuals

| EDA Dashboard | Model Comparison |
|---|---|
| ![EDA](images/eda_comprehensive.png) | ![Comparison](images/model_comparison.png) |

| Confusion Matrices | Feature Importance |
|---|---|
| ![Confusion Matrices](images/confusion_matrices.png) | ![Feature Importance](images/feature_importance.png) |


## The problem

- Only **1.83%** of records are Pre-Diabetic (about a 46:1 ratio against Non-Diabetic).
- A model that predicts "Non-Diabetic" for everyone scores about 84% accuracy and is useless for screening.
- So the project evaluates models on **per-class recall**, not overall accuracy.

## Dataset

**CDC BRFSS 2015, Diabetes Health Indicators** (`diabetes_012_health_indicators_BRFSS2015.csv`)

| Property | Value |
|---|---|
| Records | 253,680 |
| Features | 21 (binary, ordinal, continuous) |
| Target | `Diabetes_012`: 0 = no diabetes, 1 = pre-diabetes, 2 = diabetes |
| Missing values | None |

The data is not included in this repo. Download it from Kaggle: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset and place the CSV in the project root.

### Why not the UCI "Diabetes 130-US Hospitals" dataset?

I looked at it first and decided against it for this task:

- Every patient already has diabetes, so there is no Non-Diabetic class.
- It was built to predict 30-day readmission, not diabetes status.
- The HbA1c column, the only realistic way to derive risk tiers, is missing for about 80% of records.
- Creating the three classes would mean inventing labels with no ground truth.

BRFSS ships a native three-class label with no missing values, so the labels are trustworthy.

## Approach

1. **EDA**: class distribution, correlations, boxplots, binary feature prevalence (`eda_analysis.py`).
2. **Split**: stratified 80/20 (202,944 train / 50,736 test).
3. **Scaling**: `StandardScaler` fitted on the training set only to avoid leakage.
4. **Imbalance handling**: SMOTE applied to the training set only (Pre-Diabetic 3,705 to 50,000, Diabetic 28,277 to 50,000), plus class weights in the Random Forest.
5. **Models**: Random Forest, Gradient Boosting, AdaBoost, Soft Voting, Stacking (`train_models.py`).
6. **Model selection**: composite score = (Pre-Diabetic recall + Diabetic recall) / 2.
7. **Deployment**: Streamlit app (`app.py`).

### Imbalance experiments

| Attempt | Setup | Pre-D recall | Diabetic recall | Outcome |
|---|---|---|---|---|
| 1 | SMOTE-ENN | 71.2% | 0.0% | ENN removed about 95% of Diabetic training samples |
| 2 | SMOTE 40k/40k, light class weights | 6.7% | 41.2% | Pre-Diabetic nearly ignored |
| 3 (final) | SMOTE 50k/50k, class weights {0:1, 1:6, 2:3} | 15.1% | 55.4% | Best balance across both minority classes |

## Results

Held-out test set, 50,736 records.

| Model | Accuracy | Pre-D recall | Diabetic recall | Composite |
|---|---|---|---|---|
| **Random Forest (selected)** | 74.13% | 15.12% | 55.41% | 35.26% |
| Gradient Boosting | 84.94% | 0.00% | 21.94% | 10.97% |
| AdaBoost | 83.05% | 1.08% | 37.66% | 19.37% |
| Voting (soft) | 82.77% | 0.11% | 38.27% | 19.19% |
| Stacking | 84.41% | 0.11% | 16.01% | 8.06% |

Random Forest, final classification report:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Non-Diabetic | 0.93 | 0.79 | 0.85 |
| Pre-Diabetic | 0.04 | 0.15 | 0.06 |
| Diabetic | 0.37 | 0.55 | 0.44 |

Top features by Random Forest importance: GenHlth, Income, Age, BMI, HighBP, Education, HighChol.

### Key findings

- Gradient Boosting has the best accuracy (84.94%) and never detects a Pre-Diabetic case. Accuracy alone would have picked the wrong model.
- Plain SMOTE worked better than SMOTE-ENN here because ENN cleaning wiped out most Diabetic samples.
- Boosting models did not respond to SMOTE the way the class-weighted Random Forest did.

## Project structure

```
.
├── app.py                 # Streamlit web app
├── eda_analysis.py        # exploratory data analysis and plots
├── train_models.py        # preprocessing, training, evaluation, model saving
├── requirements.txt
├── images/                # screenshots used in this README
├── LICENSE
└── README.md
```

`train_models.py` creates a `models/` folder (best model, scaler, feature names, feature importances, comparison table) and the evaluation charts. These are generated files and are not committed.

## Getting started

```bash
# 1. Create an environment
conda create -n diabetes_ml python=3.9 -y
conda activate diabetes_ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Put diabetes_012_health_indicators_BRFSS2015.csv in the project root

# 4. Run the EDA (saves plots)
python eda_analysis.py

# 5. Train and evaluate all models (about 10 to 20 minutes, Stacking is the slow one)
python train_models.py

# 6. Launch the app
streamlit run app.py
```

The app opens at http://localhost:8501. If you retrain, delete the old `models/` folder first so the scaler and model stay in sync.

## Limitations

- **Low Pre-Diabetic precision (about 4%).** Most Pre-Diabetic predictions are false alarms, so a positive result needs a lab test (fasting glucose or HbA1c) to confirm.
- **Self-reported survey data.** Values like BMI and activity level are noisy.
- **Single train/test split.** No cross-validation or confidence intervals yet, and the test set has only 926 Pre-Diabetic cases, so that recall figure is unstable.
- **US population.** The model may not transfer to other populations.
- **Not a medical device.** It is a student project and screening prototype, not a diagnostic tool.

## Future work

- Stratified cross-validation with SMOTE inside the pipeline
- Decision-threshold tuning and precision-recall curves for the minority classes
- Probability calibration
- XGBoost / LightGBM with per-class weighting
- SHAP explanations in the app

## Data and references

- Centers for Disease Control and Prevention, Behavioral Risk Factor Surveillance System, 2015.
- A. Teboul, Diabetes Health Indicators Dataset (Kaggle / UCI).
- N. V. Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique," JAIR, 2002.
- L. Breiman, "Random Forests," Machine Learning, 2001.

## License

MIT, see [LICENSE](LICENSE).

## Author

Ghulam Murtaza, BSCS student. [GitHub](https://github.com/ghulam-murtaza-codes) | [LinkedIn](https://www.linkedin.com/in/ghulam-murtaza-codes)

## Disclaimer

This tool is for educational purposes only. It does not provide medical advice, diagnosis or treatment. Consult a qualified healthcare professional for any health concern.
