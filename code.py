"""EBC2177 programming assignment, Steps 1 to 4.

Run with python code.py. Keep the CSV export of the downloaded workbook
beside this script. The script loads that file locally.
Packages: pandas, NumPy, Matplotlib, and scikit-learn.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    # Step 1: Problem definition
    # Each row is a credit card client in Taiwan. We use information available
    # through September 2005 to predict default the following month (1 = yes).
    # A bank could use these scores to flag accounts for review.
    # Source: I-Cheng Yeh (2009), UCI, https://doi.org/10.24432/C55S3H
    data_path = Path(__file__).with_name("default of credit card clients.csv")
    # The workbook export has variable IDs on row 1 and column names on row 2.
    credit = pd.read_csv(data_path, skiprows=1)

    # The repayment, bill, and payment columns run from September to April.
    months = ["sep", "aug", "jul", "jun", "may", "apr"]
    repayment_columns = [f"status_{month}" for month in months]
    bill_columns = [f"bill_{month}" for month in months]
    payment_columns = [f"payment_{month}" for month in months]
    demographic_columns = ["sex", "education", "marriage", "age"]
    feature_names = (
        ["credit_limit"] + demographic_columns + repayment_columns
        + bill_columns + payment_columns
    )
    workbook_features = (
        ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
        + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
        + [f"BILL_AMT{i}" for i in range(1, 7)]
        + [f"PAY_AMT{i}" for i in range(1, 7)]
    )
    rename_columns = dict(zip(workbook_features, feature_names))
    rename_columns["default payment next month"] = "default"
    credit = credit.rename(columns=rename_columns)

    # Split before exploration and preprocessing. Stratification keeps about
    # the same default rate in each set. All three models use these same rows.
    train, remaining = train_test_split(
        credit, test_size=0.4, stratify=credit["default"], random_state=6
    )
    validation, test = train_test_split(
        remaining, test_size=0.5, stratify=remaining["default"], random_state=6
    )

    # Step 2: Exploratory data analysis
    print("\nStep 2: Exploratory data analysis")
    print(f"{len(credit)} clients, {len(feature_names)} original predictors")
    print(f"Split sizes: {len(train)} train, {len(validation)} validation, {len(test)} test")
    print(f"Training defaults: {train['default'].mean():.1%}")
    print(train["default"].value_counts().sort_index())
    print(f"Missing cells in training: {train.isna().sum().sum()}")
    print(f"Repeated customer IDs in training: {train['ID'].duplicated().sum()}")

    amount_columns = ["credit_limit"] + bill_columns + payment_columns
    print("\nTraining amounts in NT dollars:")
    print(train[amount_columns].describe().T.round(1).to_string())
    status_summary = train.groupby("status_sep")["default"].agg(["size", "mean"])
    status_summary = status_summary.rename(columns={"size": "clients", "mean": "default_rate"})
    print("\nTraining default rate by September repayment status:")
    print(status_summary.round(3))
    print("\nObserved repayment codes:")
    for column in repayment_columns:
        print(column, sorted(train[column].unique().tolist()))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    train["default"].value_counts().sort_index().plot.bar(
        ax=axes[0, 0], rot=0, xlabel="Default next month", ylabel="Clients",
        title="Training class distribution"
    )
    status_summary["default_rate"].plot.bar(
        ax=axes[0, 1], rot=0, xlabel="September repayment status",
        ylabel="Proportion defaulting", title="Default rate by repayment status"
    )
    for column, title, ax in [
        ("credit_limit", "Credit limit", axes[1, 0]),
        ("bill_sep", "September bill", axes[1, 1]),
    ]:
        amounts = train[column] / 1000
        bins = np.histogram_bin_edges(amounts, bins=35)
        for label, name in [(0, "No default"), (1, "Default")]:
            ax.hist(
                amounts[train["default"] == label],
                bins=bins, density=True, alpha=0.6, label=name
            )
        ax.set(title=title, xlabel="Thousands of NT dollars", ylabel="Density")
        ax.legend()
    fig.suptitle("Training data")

    # Use financial predictors for this first comparison. ID is an identifier.
    # We leave out demographic features and keep the observed amount outliers:
    # an unusually large balance or a credit on an account may still be real.
    # Treat repayment status as categorical since UCI's description does not
    # define every code observed in the CSV.
    predictors = amount_columns + repayment_columns
    status_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocess = ColumnTransformer([
        ("amounts", StandardScaler(), amount_columns),
        ("status", status_encoder, repayment_columns),
    ])
    x_train = preprocess.fit_transform(train[predictors])
    x_val = preprocess.transform(validation[predictors])
    y_train = train["default"]
    y_val = validation["default"]

    # Step 3: Model construction
    # Select each model's hyperparameter on validation average precision (AP).
    # AP summarizes precision and recall across thresholds for the default class.
    print("\nStep 3: Model construction (AP = average precision)")

    logistic_models, logistic_scores = {}, []
    for c in [0.01, 0.1, 1, 10]:
        model = LogisticRegression(C=c, max_iter=1000)
        model.fit(x_train, y_train)
        logistic_models[c] = model
        logistic_scores.append([
            average_precision_score(y_train, model.predict_proba(x_train)[:, 1]),
            average_precision_score(y_val, model.predict_proba(x_val)[:, 1]),
        ])
    logistic_results = pd.DataFrame(
        logistic_scores, index=pd.Index(logistic_models, name="C"),
        columns=["Train AP", "Validation AP"]
    )
    best_c = logistic_results["Validation AP"].idxmax()
    print("\nLogistic regression:")
    print(logistic_results.round(4))
    print(f"Selected C: {best_c}")

    # A tree uses the same encoded features. Scaling amounts preserves their order.
    trees, tree_scores = {}, []
    for depth in [2, 4, 6, 8]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=6)
        tree.fit(x_train, y_train)
        trees[depth] = tree
        tree_scores.append([
            average_precision_score(y_train, tree.predict_proba(x_train)[:, 1]),
            average_precision_score(y_val, tree.predict_proba(x_val)[:, 1]),
        ])
    tree_results = pd.DataFrame(
        tree_scores, index=pd.Index(trees, name="max_depth"),
        columns=["Train AP", "Validation AP"]
    )
    best_depth = tree_results["Validation AP"].idxmax()
    print("\nClassification tree:")
    print(tree_results.round(4))
    print(f"Selected max_depth: {best_depth}")

    # Like Neural Networks B, keep the architecture fixed and vary alpha.
    networks, network_scores = {}, []
    for alpha in [0.25, 1, 1.5, 2.5]:
        network = MLPClassifier(
            hidden_layer_sizes=(8, 8), activation="tanh", solver="sgd",
            learning_rate_init=0.1, alpha=alpha, max_iter=1000,
            n_iter_no_change=20, random_state=6
        )
        network.fit(x_train, y_train)
        networks[alpha] = network
        network_scores.append([
            average_precision_score(y_train, network.predict_proba(x_train)[:, 1]),
            average_precision_score(y_val, network.predict_proba(x_val)[:, 1]),
        ])
    network_results = pd.DataFrame(
        network_scores, index=pd.Index(networks, name="alpha"),
        columns=["Train AP", "Validation AP"]
    )
    best_alpha = network_results["Validation AP"].idxmax()
    print("\nANN (multilayer perceptron):")
    print(network_results.round(4))
    print(f"Selected alpha: {best_alpha}")

    # Step 4: Model evaluation
    # The test set is used only after we have selected all hyperparameters.
    print("\nStep 4: Held-out test results")
    x_test = preprocess.transform(test[predictors])
    y_test = test["default"]
    models = {
        "Logistic regression": logistic_models[best_c],
        "Classification tree": trees[best_depth],
        "ANN": networks[best_alpha],
    }
    test_scores = {name: model.predict_proba(x_test)[:, 1] for name, model in models.items()}

    # Independent uniform scores give a random ranking. For hard predictions,
    # set the baseline cutoff so its expected positive rate is the training rate.
    rng = np.random.default_rng(6)
    test_scores["Random baseline"] = rng.random(len(test))
    random_cutoff = 1 - y_train.mean()

    results = []
    confusion_matrices = {}
    _, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, scores in test_scores.items():
        threshold = random_cutoff if name == "Random baseline" else 0.5
        predicted = scores >= threshold
        results.append([
            name, average_precision_score(y_test, scores), roc_auc_score(y_test, scores),
            threshold, precision_score(y_test, predicted, zero_division=0),
            recall_score(y_test, predicted),
        ])
        confusion_matrices[name] = confusion_matrix(y_test, predicted)
        PrecisionRecallDisplay.from_predictions(y_test, scores, name=name, ax=ax_pr)
        RocCurveDisplay.from_predictions(y_test, scores, name=name, ax=ax_roc)

    table = pd.DataFrame(
        results, columns=["Model", "AP", "ROC AUC", "Threshold", "Precision", "Recall"]
    ).set_index("Model")
    print(f"Test default rate: {y_test.mean():.1%}")
    print(table.round(4))
    best_name = table.loc[list(models), "AP"].idxmax()
    print(f"Highest test average precision: {best_name}")
    for name, matrix in confusion_matrices.items():
        tn, fp, fn, tp = matrix.ravel()
        print(f"{name}: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Threshold metrics are illustrative. To choose a real review cutoff,
    # consider how many missed defaults and false alarms the bank can tolerate.
    # This dataset represents a single historical cohort. A deployment decision
    # would also need evaluation on more recent clients and checks across groups.
    ax_pr.set_title("Precision–recall on the test set")
    ax_roc.set_title("ROC on the test set")
    plt.show()


if __name__ == "__main__":
    main()
