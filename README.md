# KC Lifestyle-Based Machine Learning Classifier

This project applies machine learning (ML) approaches to identify lifestyle, demographic, and behavioral factors associated with keratoconus (KC) and to develop a lifestyle-based KC classification framework. The code is implemented in Python and utilizes multiple libraries, including scikit-learn, xgboost, lightgbm, catboost, imbalanced-learn, shap, statsmodels, and scikit-optimize, for data preprocessing, feature selection, model development, calibration analysis, performance evaluation, and model interpretability.

## Dataset Description

The dataset comprises questionnaire-based variables related to:
- Demographic characteristics
- Socioeconomic status
- Eye‑rubbing behaviors (frequency, duration, intensity, position)
- Sleep habits (sleeping position, use of eye coverings, snoring/apnea)
- Allergy history (allergic conjunctivitis, allergic diseases)
- Occupational status
- Body mass index

The target variable is the diagnostic group: **KC** or **Control**. Input datasets are provided in Excel format.

## Data Preprocessing

- Continuous variables (e.g., BMI) are standardized using `StandardScaler`.
- Ordinal categorical variables are encoded using `OrdinalEncoder`.
- Nominal categorical variables are transformed using one‑hot encoding.
- Missing values are imputed with means (numerical) or modes (categorical).

## Machine Learning Algorithms

Six ML algorithms are implemented and compared:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- LightGBM
- CatBoost

Hyperparameters for all models are optimized using **Bayesian optimization** with **five‑fold cross‑validation**.

## Performance Evaluation

Model performance is evaluated using:

- Accuracy
- Sensitivity (Recall)
- Specificity
- F1 score
- Area Under the Receiver Operating Characteristic Curve (AUROC)
- Area Under the Precision‑Recall Curve (AUPRC)
- Brier score

## Calibration Assessment

Calibration performance is assessed using:

- Calibration curves
- Brier scores
- Hosmer‑Lemeshow test

## Model Interpretability

The workflow generates the following visualizations and outputs:

- Receiver operating characteristic (ROC) curves
- Precision‑recall (PR) curves
- Confusion matrices
- Calibration plots
- Feature importance bar plots (for tree‑based models)
- SHAP summary plots (dot and bar)

## Project Structure

KC_Lifestyle_ML_Classifier/
├── main.py               # Main analysis pipeline
├── README.md             # This file
├── data/                 # (Optional) Place Excel data files here
└── outputs_{model_name}/ # Generated automatically for each model
## Requirements

- Python 3.8+
- Libraries: see imports in `main.py` (pandas, numpy, scikit‑learn, xgboost, lightgbm, catboost, imbalanced‑learn, shap, statsmodels, scikit‑optimize, matplotlib, seaborn, etc.)

## Usage

1. Prepare your Excel data files (training and test sets) following the expected column structure.
2. Update file paths in `main.py` if necessary (default: `./1.xlsx` for training, `./test.xlsx` for testing).
3. Run the pipeline:
   ```bash
   python main.py

4. Results for each model will be saved in separate `outputs_{model_name}/` directories.

## Notes

- Depending on your local computing environment, some file paths may require modification before execution.
- The code applies SMOTE to balance the training set before model fitting.

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.