import os
import warnings
import dill
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import cross_validate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import RFE
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve
from statsmodels.stats.proportion import proportion_confint
from skopt import BayesSearchCV
import shap
from sklearn.svm import SVC
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import statsmodels.api as sm
import numpy as np
from scipy.stats import chi2


# Hosmer-Lemeshow test
def hosmer_lemeshow_test(y_true, y_pred, bins=10):
    data = pd.DataFrame({'true': y_true, 'pred': y_pred})
    data['bin'] = pd.qcut(data['pred'], bins, duplicates='drop')
    observed = data.groupby('bin')['true'].sum()
    expected = data.groupby('bin')['pred'].mean() * data.groupby('bin')['true'].count()
    hl_stat = (((observed - expected) ** 2) / expected).sum()
    p_value = 1 - sm.stats.chisqprob(hl_stat, bins - 2)
    return hl_stat, p_value


# Hosmer-Lemeshow test
def hosmer_lemeshow_test(y_true, y_pred, bins=10):
    data = pd.DataFrame({'true': y_true, 'pred': y_pred})
    data['bin'] = pd.qcut(data['pred'], bins, duplicates='drop')
    observed = data.groupby('bin')['true'].sum()
    expected = data.groupby('bin')['pred'].mean() * data.groupby('bin')['true'].count()
    hl_stat = (((observed - expected) ** 2) / expected).sum()
    p_value = chi2.sf(hl_stat, bins - 2)
    return hl_stat, p_value


def save_shap_visualization(model, X_train, feature_names, output_dir, model_name):
    # SHAP
    if model_name == "SVM":
        X_train = X_train[:29]
        explainer = shap.KernelExplainer(model.predict_proba, X_train[:29])
        shap_values = explainer(X_train[:29])
    elif model_name == ["XGBoost", "RandomForest"]:
        explainer = shap.TreeExplainer(model, X_train)
        shap_values = explainer(X_train)
    else:
        explainer = shap.Explainer(model, X_train)
        shap_values = explainer(X_train)
    if len(shap_values.shape) > 2:
        shap_values = shap_values[:, :, 0]
    shap.summary_plot(shap_values, X_train, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(output_dir, "shap_summary_dot.png"))
    plt.close()
    shap.summary_plot(shap_values, X_train, feature_names=feature_names, plot_type="bar", show=False)
    plt.savefig(os.path.join(output_dir, "shap_summary_bar.png"))
    plt.close()


warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

LABELS = ["KC", "Control"]


def wilson_ci(count, nobs, alpha=0.05):
    # calculate 95% CIs，Wilson method
    return proportion_confint(count, nobs, alpha=alpha, method='wilson')


def save_evaluate_pingu(y_test, y_test_pred, y_test_pred_score, outputs_path):
    # calculate confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    TN, FP, FN, TP = cm.ravel()

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    sensitivity = TP / (TP + FN)  # Recall
    specificity = TN / (TN + FP)
    f1 = 2 * TP / (2 * TP + FP + FN)
    auc_roc = roc_auc_score(y_test, y_test_pred_score)

    # calculate AUPRC
    precision, recall, _ = precision_recall_curve(y_test, y_test_pred_score)
    auc_prc = auc(recall, precision)

    # calculate 95% CI (Wilson method)
    acc_ci_low, acc_ci_high = wilson_ci(TP + TN, TP + TN + FP + FN)
    sens_ci_low, sens_ci_high = wilson_ci(TP, TP + FN)
    spec_ci_low, spec_ci_high = wilson_ci(TN, TN + FP)

    results = (
        f"Accuracy: {accuracy:.4f} (95% CI: {acc_ci_low:.4f} - {acc_ci_high:.4f})\n"
        f"Sensitivity: {sensitivity:.4f} (95% CI: {sens_ci_low:.4f} - {sens_ci_high:.4f})\n"
        f"Specificity: {specificity:.4f} (95% CI: {spec_ci_low:.4f} - {spec_ci_high:.4f})\n"
        f"F1-Score: {f1:.4f}\n"
        f"AUROC: {auc_roc:.4f}\n"
        f"AUPRC: {auc_prc:.4f}\n"
    )

    # save results
    save_txt(outputs_path, results)
    print(results)


def plot_calibration_curve(y_test, y_test_pred_score, model_name, output_path):
    # draw calibration curve
    prob_true, prob_pred = calibration_curve(y_test, y_test_pred_score, n_bins=10, strategy='uniform')
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6.4, 4.8), dpi=100)
    ax.plot(prob_pred, prob_true, marker='o', label=f"{model_name} Calibration Curve")
    ax.plot([0, 1], [0, 1], linestyle='--', color='r')
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("True probability")
    ax.set_title(f"Calibration Curve for {model_name}")
    plt.legend(loc="lower right")
    plt.savefig(output_path)
    plt.close()


def save_txt(filepath, data):
    # save file
    with open(filepath, "w", encoding="utf-8") as fw:
        fw.write(data)
    print(f"{filepath} saving...")


def save_pkl(filepath, data):
    # save model
    with open(filepath, "wb") as fw:
        dill.dump(data, fw)
    print(f"[{filepath}] data saving...")


def load_pkl(filepath):
    # load model
    with open(filepath, "rb") as fr:
        data = dill.load(fr, encoding="utf-8")
    print(f"[{filepath}] data loading...")
    return data


def standard_scaler(values, scaler_path, mode="train"):
    # standardize data
    if mode == "train":
        scaler = StandardScaler()
        scaler.fit(values)
        save_pkl(scaler_path, scaler)
    else:
        scaler = load_pkl(scaler_path)
    return scaler.transform(values)


def load_data(data_path, continuous_scaler, mode="train"):
    # load data
    continuous_columns = [
        "BMI"
    ]

    # ordinal categorical variables
    ordinal_columns = ["Sex",
                       "Education level",
                       "Age",
                       "Childhood residence",
                       "Childhood family socioeconomic status",
                       "Eye rubbing frequency",
                       "Eye rubbing duration",
                       "Eye rubbing intensity",
                       "Eye rubbing position",
                       "Sleeping position",
                       "Use of eye coverings during sleep",
                       "Snoring and sleep apnea",
                       "Allergic conjunctivitis",
                       "Allergic diseases",
                       "Daily electronic screen time, hours",
                       "Dark environment screen time, hours",
                       "Daily sunlight/UV exposure time, hours",
                       "Daily paper material reading time, hours",
                       "Nighttime work/study",
                       "Work/Study stress",
                       "Alcohol consumption"
                       ]

    # nominal categorical variables
    categorical_columns = ["Occupational status", "Rubbed eye area"
                           ]

    target_column = "Group"  # label

    data = pd.read_excel(data_path)  # read data
    data[target_column] = data[target_column].astype(int)  # convert the label column data type
    data = data.fillna(data.mean(numeric_only=True)).fillna(data.mode().iloc[0])  # impute missing values using the mean
    print(data)

    # apply ordinal encoding to ordinal categorical variables
    ordinal_encoder = OrdinalEncoder()
    data[ordinal_columns] = ordinal_encoder.fit_transform(data[ordinal_columns])

    # apply one-hot encoding to nominal categorical variables
    onehot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    categorical_data = onehot_encoder.fit_transform(data[categorical_columns])

    # standardize continuous variables
    continuous_data = standard_scaler(
        data[continuous_columns].values, continuous_scaler, mode=mode
    )

    # combine the processed data
    X = np.hstack((continuous_data, data[ordinal_columns].values, categorical_data))
    y = data[target_column].values  # extract the label column
    feature_names = continuous_columns + ordinal_columns + list(
        onehot_encoder.get_feature_names_out(categorical_columns))

    return X, y, feature_names


def load_test_data(test_data_path, continuous_scaler):
    # load test data
    continuous_columns = [
        "BMI"
    ]

    # ordinal categorical variables
    ordinal_columns = ["Sex",
                       "Education level",
                       "Age",
                       "Childhood residence",
                       "Childhood family socioeconomic status",
                       "Eye rubbing frequency",
                       "Eye rubbing duration",
                       "Eye rubbing intensity",
                       "Eye rubbing position",
                       "Sleeping position",
                       "Use of eye coverings during sleep",
                       "Snoring and sleep apnea",
                       "Allergic conjunctivitis",
                       "Allergic diseases",
                       "Daily electronic screen time, hours",
                       "Dark environment screen time, hours",
                       "Daily sunlight/UV exposure time, hours",
                       "Daily paper material reading time, hours",
                       "Nighttime work/study",
                       "Work/Study stress",
                       "Alcohol consumption"
                       ]

    # nominal categorical variables
    categorical_columns = ["Occupational status", "Rubbed eye area"
                           ]

    target_column = "Group"

    # read test data
    data = pd.read_excel(test_data_path)
    data[target_column] = data[target_column].astype(int)
    data = data.fillna(data.mean(numeric_only=True)).fillna(data.mode().iloc[0])

    # apply ordinal encoding to ordinal categorical variables
    ordinal_encoder = OrdinalEncoder()
    data[ordinal_columns] = ordinal_encoder.fit_transform(data[ordinal_columns])

    # apply one-hot encoding to nominal categorical variables
    onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    categorical_data = onehot_encoder.fit_transform(data[categorical_columns])

    # nominal categorical variables
    continuous_data = standard_scaler(data[continuous_columns].values, continuous_scaler, mode='test')

    # combine the processed data
    X_test = np.hstack((continuous_data, data[ordinal_columns].values, categorical_data))
    y_test = data[target_column].values
    return X_test, y_test


def save_cross_val_evaluate(scores, output_path):
    # save cross validation results
    evaluate_result = ""
    evaluate_result += f"cross validation results:"
    evaluate_result += f"\nAccuracy: {round(scores[f'test_accuracy'].mean(), 4)} (+/-) {round(scores[f'test_accuracy'].std(), 4)}"  # accuracy
    evaluate_result += f"\nPrecision: {round(scores[f'test_precision_macro'].mean(), 4)} (+/-) {round(scores[f'test_precision_macro'].std(), 4)}"  # precision
    evaluate_result += f"\nRecall: {round(scores[f'test_recall_macro'].mean(), 4)} (+/-) {round(scores[f'test_recall_macro'].std(), 4)}"  # recall
    evaluate_result += f"\nF1-Score: {round(scores[f'test_f1_macro'].mean(), 4)} (+/-) {round(scores[f'test_f1_macro'].std(), 4)}"  # F1-Score
    evaluate_result += (
        f"\nAUC: {round(scores[f'test_roc_auc'].mean(), 4)} (+/-) {round(scores[f'test_roc_auc'].std(), 4)}"  # AUC
    )
    print(evaluate_result)
    save_txt(output_path, evaluate_result)


def save_evaluate(y_test, y_test_pred, outputs_path):
    # save confusion matrix
    test_report = classification_report(
        y_test,
        y_test_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        digits=4,
    )
    test_matrix = confusion_matrix(y_test, y_test_pred)

    results = (
            "classification report:\n" + test_report + "\nconfusion matrix\n" + str(test_matrix)
    )
    save_txt(outputs_path, results)
    print(results)


def plot_confusion_matrix(y_test, y_test_pred, output_path):
    # draw confusion matrix
    matrix = confusion_matrix(y_test, y_test_pred)
    # matrix = matrix.astype("float") / matrix.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6.4, 4.8), dpi=100)
    sns.heatmap(matrix, annot=True, fmt=".0f", linewidths=0.5, square=True, cmap="Blues", ax=ax)
    ax.set_title("Confusion matrix visualization")
    ax.set_xlabel("Real label")
    ax.set_ylabel("Predictive label")
    ax.set_xticks([x + 0.5 for x in range(len(LABELS))], LABELS, rotation=0)
    ax.set_yticks([x + 0.5 for x in range(len(LABELS))], LABELS, rotation=0)
    plt.savefig(output_path)
    # plt.show()
    plt.close()


def plot_roc(y_test, y_test_pred_score, output_path):
    # draw ROC curve
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6.4, 4.8), dpi=100)
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_test,
        y_test_pred_score,
    )
    roc_auc = auc(false_positive_rate, true_positive_rate)  # calculate AUC
    ax.plot(false_positive_rate, true_positive_rate, label=f"AUC = {roc_auc:0.4f}")
    ax.plot([0, 1], [0, 1], "r--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Model ROC visualization")
    plt.legend(loc="lower right")
    plt.savefig(output_path)
    # plt.show()
    plt.close()


def plot_pr(y_test, y_test_pred_score, output_path):
    # draw Precision-Recall curve
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6.4, 4.8), dpi=100)
    precision, recall, _ = roc_curve(
        y_test,
        y_test_pred_score,
    )
    prc = auc(recall, precision)  # calculate AUC
    ax.plot(recall, precision, label=f"PRC = {prc:0.4f}")
    ax.plot([0, 1], [0, 1], "r--")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Model PR visualization")
    plt.legend(loc="lower right")
    plt.savefig(output_path)
    # plt.show()
    plt.close()


def importances_visualization(features_name, feature_importances, values_output_path, png_output_path):
    # draw importance analysis
    features_name, feature_importances = zip(
        *sorted(zip(features_name, feature_importances), key=lambda x: x[1], reverse=True)
    )

    pd.DataFrame({"features_name": features_name, "feature_importances": feature_importances}).to_csv(
        values_output_path, index=False
    )  # save feature importance

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(16, 9), dpi=100)

    ax.bar(features_name, feature_importances, width=0.5)
    for x, y in zip(range(len(features_name)), [round(item, 4) for item in feature_importances]):
        ax.text(x=x, y=y, s=y, ha="center", va="bottom")

    ax.set_xticks(range(len(features_name)), features_name, rotation=90)
    ax.set_xlabel("feature", fontsize=12)
    ax.set_ylabel("importance", fontsize=12)
    ax.set_title("feature importance analysis", fontsize=14)
    plt.tight_layout()
    plt.savefig(png_output_path)
    # plt.show()
    plt.close()


if __name__ == "__main__":
    for model_name in ["XGBoost", "SVM", "RandomForest", "LogisticRegression", "LightGBM", "CatBoost"]:
        print(f"\n\nModel name:{model_name}")
        root_dir = os.path.abspath(os.path.dirname(__file__))
        data_dir = os.path.join(root_dir, "data")
        outputs_dir = os.path.join(root_dir, f"outputs_{model_name}")
        os.makedirs(outputs_dir, exist_ok=True)

        X, y, features_columns = load_data("./1.xlsx", os.path.join(outputs_dir, "features_scaler.pkl"))

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        print("Label distribution of training set before SMOTE processing：\n", pd.Series(y_train).value_counts())
        smote = SMOTE(random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        print("Label distribution of training set after SMOTE processing：\n", pd.Series(y_train_smote).value_counts())
        if model_name == "RandomForest" or model_name == "XGBoost":
            if model_name == "RandomForest":
                param_space = {
                    'n_estimators': (10, 500),
                    'max_depth': (1, 50),
                    'min_samples_split': (2, 10),
                    'min_samples_leaf': (1, 10),
                    'max_features': ('sqrt', 'log2', None),
                    'bootstrap': [True, False]
                }
                # using Bayesian optimizer for hyperparameter search
                model = BayesSearchCV(
                    estimator=RandomForestClassifier(random_state=42),
                    search_spaces=param_space,
                    n_iter=32,
                    cv=5,
                    n_jobs=-1,
                    random_state=42
                )
            else:
                # define XGBoost hyperparameter search space
                xgb_param_space = {
                    'n_estimators': (50, 500),
                    'max_depth': (3, 10),
                    'learning_rate': (0.01, 1.0, 'log-uniform'),
                    'subsample': (0.6, 1.0),
                    'colsample_bytree': (0.6, 1.0),
                    'gamma': (0, 5),
                    'reg_alpha': (0, 5),
                    'reg_lambda': (0, 5)
                }

                # initialize XGBClassifier and Bayesian optimizer
                xgb_clf = XGBClassifier(eval_metric='mlogloss')
                model = BayesSearchCV(estimator=xgb_clf, search_spaces=xgb_param_space, n_iter=30, cv=5, n_jobs=-1)

        # initialize different models
        if model_name == "LogisticRegression":
            # define LogisticRegression hyperparameter search space
            logreg_param_space = {
                'C': (1e-6, 1e+6, 'log-uniform'),
                'penalty': ['l2', None],
            }
            # initialize LogisticRegression and Bayesian optimizer
            logreg = LogisticRegression(max_iter=1000)
            model = BayesSearchCV(estimator=logreg, search_spaces=logreg_param_space, n_iter=30, cv=5, n_jobs=-1)
        elif model_name == "LightGBM":
            # define LightGBM hyperparameter search space
            lgb_param_space = {
                'n_estimators': (50, 500),
                'num_leaves': (20, 100),
                'learning_rate': (0.01, 1.0, 'log-uniform'),
                'min_child_samples': (10, 100),
                'subsample': (0.6, 1.0),
                'colsample_bytree': (0.6, 1.0)
            }

            # initialize LGBMClassifier and Bayesian optimizer
            lgb_clf = LGBMClassifier()
            model = BayesSearchCV(estimator=lgb_clf, search_spaces=lgb_param_space, n_iter=30, cv=5, n_jobs=-1)
            # model = LGBMClassifier(random_state=42)
        elif model_name == "CatBoost":
            # define CatBoost hyperparameter search space
            catboost_param_space = {
                'iterations': (100, 500),
                'depth': (3, 10),
                'learning_rate': (0.01, 1.0, 'log-uniform'),
                'l2_leaf_reg': (1, 10),
                'border_count': (32, 255)
            }

            # initialize CatBoostClassifier and Bayesian optimizer
            catboost_clf = CatBoostClassifier(silent=True)
            model = BayesSearchCV(estimator=catboost_clf, search_spaces=catboost_param_space, n_iter=30, cv=5,
                                  n_jobs=-1)
        # SVM
        elif model_name == "SVM":
            # define SVM hyperparameter search space
            svm_param_space = {
                'kernel': ['linear', 'poly', 'rbf', 'sigmoid'],
            }
            # initialize SVC and Bayesian optimizer
            svm_clf = SVC(random_state=42, probability=True)
            model = BayesSearchCV(estimator=svm_clf, search_spaces=svm_param_space, n_iter=30, cv=3, n_jobs=-1)
        # train model
        model.fit(X_train_smote, y_train_smote)
        # output optimal hyperparameters
        print("Best Parameters:", model.best_params_)

        model = model.best_estimator_
        scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
        scores = cross_validate(model, X, y, scoring=scoring, cv=5)
        save_cross_val_evaluate(scores, os.path.join(outputs_dir, "cross_val_evaluate.txt"))

        # save model
        save_pkl(os.path.join(outputs_dir, f"{model_name}.pkl"), model)

        # load test data
        X_specified_test, y_specified_test = load_test_data(
            './test.xlsx', os.path.join(outputs_dir, "features_scaler.pkl")
        )

        # evaluate on the test dataset
        y_test_pred_specified = model.predict(X_specified_test)

        # save evaluation results
        save_evaluate(y_specified_test, y_test_pred_specified, os.path.join(outputs_dir, "specified_test_evaluate.txt"))

        # visualize results
        plot_confusion_matrix(y_specified_test, y_test_pred_specified,
                              os.path.join(outputs_dir, "specified_confusion_matrix.png"))

        y_specified_test_pred_score = model.predict_proba(X_specified_test)[:, 1]
        plot_roc(y_specified_test, y_specified_test_pred_score, os.path.join(outputs_dir, "specified_roc.png"))
        plot_pr(y_specified_test, y_specified_test_pred_score, os.path.join(outputs_dir, "specified_pr.png"))

        # save calibration curve
        plot_calibration_curve(y_specified_test, y_specified_test_pred_score, model_name,
                               os.path.join(outputs_dir, "calibration_curve.png"))
        # save evaluation results
        save_evaluate_pingu(y_specified_test, y_test_pred_specified, y_specified_test_pred_score,
                            os.path.join(outputs_dir, "evaluate_pingu.txt"))

        # Hosmer-Lemeshow test
        hl_stat, hl_p_value = hosmer_lemeshow_test(y_specified_test, y_specified_test_pred_score)
        with open(os.path.join(outputs_dir, "hosmer_lemeshow.txt"), 'w') as f:
            f.write(f"Hosmer-Lemeshow Test Statistic: {hl_stat}\nP-value: {hl_p_value}\n")

        # calculate Brier score
        brier_score = brier_score_loss(y_specified_test, y_specified_test_pred_score)
        with open(os.path.join(outputs_dir, "brier_score.txt"), 'w') as f:
            f.write(f"Brier Score: {brier_score}\n")

        if model_name == "RandomForest":
            importances_visualization(features_columns, model.feature_importances_,
                                      os.path.join(outputs_dir, "features_importances_values.csv"),
                                      os.path.join(outputs_dir, "features_importances.png"))


def count_features(features):
    # calculate the number of features
    num_features = len(features)
    print(f" {num_features} ")
    return num_features
