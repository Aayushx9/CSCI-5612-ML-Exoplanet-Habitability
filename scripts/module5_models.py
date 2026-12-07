# MODULE 5 - GdBoost, Xgboost and Model Comparison
# GDBOOST 
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42

numeric = ["disc_year", "sy_dist", "S_METALLICITY", "S_AGE"]
categorical = ["discoverymethod"]
features = categorical + numeric

# Load the NASA and Habitable Worlds Catalog data
nasa = pd.read_csv("exoplanets_raw.csv")

hwc = pd.read_csv("hwc_full.csv",low_memory=False,
    usecols=["P_NAME", "P_HABITABLE", "S_AGE", "S_METALLICITY"])

# Convert stellar measurements to numeric values
for col in ["S_AGE", "S_METALLICITY"]:
    hwc[col] = pd.to_numeric(hwc[col], errors="coerce")

# Match NASA planets with their catalog labels
data = nasa.merge(hwc, left_on="pl_name", right_on="P_NAME",how="inner",
    validate="one_to_one")

# Keep planets with an available PHL habitability assessment
data = data[data["P_HABITABLE"].notna()].copy()

# 1 = listed as potentially habitable; 0 = not listed
data["phl_listed"] = (data["P_HABITABLE"] > 0).astype(int)

X = data[features].copy()
y = data["phl_listed"].to_numpy()
groups = data["hostname"].astype(str).to_numpy()

# Keep entire planetary systems together when splitting
group_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

folds = [test_fold for _, test_fold in group_cv.split(X, y, groups)]

test_idx = np.asarray(folds[2])
remaining_idx = np.setdiff1d(np.arange(len(data)), test_idx)

validation_cv = StratifiedGroupKFold(
    n_splits=4, shuffle=True, random_state=SEED)

validation_folds = [
    fold for _, fold in validation_cv.split(X.iloc[remaining_idx], y[remaining_idx], groups[remaining_idx])]

validation_idx = remaining_idx[np.asarray(validation_folds[1])]
train_idx = np.setdiff1d(remaining_idx, validation_idx)

X_train, y_train = X.iloc[train_idx], y[train_idx]
X_validation, y_validation = X.iloc[validation_idx], y[validation_idx]
X_test, y_test = X.iloc[test_idx], y[test_idx]

# Check that no host system appears in multiple partitions
assert not (set(groups[train_idx]) & set(groups[validation_idx]))
assert not (set(groups[train_idx]) & set(groups[test_idx]))
assert not (set(groups[validation_idx]) & set(groups[test_idx]))

print("Training rows:", len(X_train))
print("Validation rows:", len(X_validation))
print("Testing rows:", len(X_test))

print("\nPositive examples:")
print("Training:", int(y_train.sum()))
print("Validation:", int(y_validation.sum()))
print("Testing:", int(y_test.sum()))

# Preprocessing is fitted on training data only
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler())])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric),
    ("categorical", categorical_pipeline, categorical)])

preprocessor.fit(X_train)

X_train_encoded = preprocessor.transform(X_train)
X_validation_encoded = preprocessor.transform(X_validation)

feature_names = preprocessor.get_feature_names_out()

# Balance the training examples so the rare positive class is not ignored
train_weights = compute_sample_weight(class_weight="balanced",y=y_train)

learning_rates = [0.03, 0.1, 0.2]
depths = [1, 2, 3]
rounds = 300

best_gb = None
gb_results = []
gb_curves = {}

for depth in depths:
    for rate in learning_rates:
        model = GradientBoostingClassifier(n_estimators=rounds, learning_rate=rate, max_depth=depth, min_samples_leaf=3, random_state=SEED)
        model.fit(X_train_encoded, y_train, sample_weight=train_weights)

        f1_curve = []
        accuracy_curve = []

        for probabilities in model.staged_predict_proba(X_validation_encoded):
            predictions = (probabilities[:, 1] >= 0.5).astype(int)
            f1_curve.append(f1_score(y_validation, predictions, zero_division=0))
            accuracy_curve.append(accuracy_score(y_validation, predictions))

        best_round = int(np.argmax(f1_curve)) + 1
        best_f1 = f1_curve[best_round - 1]

        gb_curves[(depth, rate)] = {"f1": f1_curve, "accuracy": accuracy_curve}
        gb_results.append({"depth": depth, "learning_rate": rate, "best_round": best_round, "validation_f1": best_f1})

        print(f"Depth: {depth}, Learning rate: {rate}, Best round: {best_round}, Validation F1: {best_f1:.4f}")

        if best_gb is None or best_f1 > best_gb["f1"]:
            best_gb = {"depth": depth, "learning_rate": rate, "rounds": best_round, "f1": best_f1}

print("\nBest Gradient Boosting settings:")
print(best_gb)

gb_results_df = pd.DataFrame(gb_results).sort_values("validation_f1", ascending=False)
display(gb_results_df)

plt.figure(figsize=(10, 5))

for rate in learning_rates:
    plt.plot(range(1, rounds + 1), gb_curves[(best_gb["depth"], rate)]["f1"], label=f"Learning rate = {rate}")

plt.xlabel("Number of boosting stages")
plt.ylabel("Validation F1 score")
plt.title(f"Gradient Boosting Validation F1 (Depth = {best_gb['depth']})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(10, 5))

for rate in learning_rates:
    plt.plot(range(1, rounds + 1), gb_curves[(best_gb["depth"], rate)]["accuracy"], label=f"Learning rate = {rate}")

plt.xlabel("Number of boosting stages")
plt.ylabel("Validation accuracy")
plt.title(f"Gradient Boosting Validation Accuracy (Depth = {best_gb['depth']})")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

from sklearn.base import clone

X_fit = pd.concat([X_train, X_validation])
y_fit = np.concatenate([y_train, y_validation])

final_preprocessor = clone(preprocessor)
final_preprocessor.fit(X_fit)

X_fit_encoded = final_preprocessor.transform(X_fit)
X_test_encoded = final_preprocessor.transform(X_test)

fit_weights = compute_sample_weight(class_weight="balanced", y=y_fit)

gb_final = GradientBoostingClassifier(n_estimators=best_gb["rounds"], learning_rate=best_gb["learning_rate"], max_depth=best_gb["depth"], min_samples_leaf=3, random_state=SEED)
gb_final.fit(X_fit_encoded, y_fit, sample_weight=fit_weights)

gb_predictions = gb_final.predict(X_test_encoded)

gb_accuracy = accuracy_score(y_test, gb_predictions)
gb_precision = precision_score(y_test, gb_predictions, zero_division=0)
gb_recall = recall_score(y_test, gb_predictions, zero_division=0)
gb_f1 = f1_score(y_test, gb_predictions, zero_division=0)

print("Gradient Boosting Test Results")
print(f"Accuracy:  {gb_accuracy:.4f}")
print(f"Precision: {gb_precision:.4f}")
print(f"Recall:    {gb_recall:.4f}")
print(f"F1 Score:  {gb_f1:.4f}")

gb_cm = confusion_matrix(y_test, gb_predictions)

plt.figure(figsize=(5, 4))
plt.imshow(gb_cm, cmap="Blues")
plt.title("Gradient Boosting Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Not Listed", "Listed"])
plt.yticks([0, 1], ["Not Listed", "Listed"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, gb_cm[i, j], ha="center", va="center")

plt.colorbar()
plt.show()

gb_importance = pd.Series(gb_final.feature_importances_, index=final_preprocessor.get_feature_names_out()).sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))
gb_importance.sort_values().plot(kind="barh")
plt.xlabel("Feature Importance")
plt.title("Top 10 Gradient Boosting Features")
plt.grid(axis="x", alpha=0.3)
plt.show()

# XGBoost
negative_positive_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
xgb_rates = [0.03, 0.1, 0.2]
xgb_depths = [1, 2, 3]
best_xgb = None
xgb_results = []
xgb_curves = {}

for depth in xgb_depths:
    for rate in xgb_rates:
        model = XGBClassifier(n_estimators=400, learning_rate=rate, max_depth=depth, min_child_weight=1, subsample=0.85, colsample_bytree=0.9, gamma=0.1, reg_lambda=1.0, scale_pos_weight=negative_positive_ratio, objective="binary:logistic", eval_metric="logloss", early_stopping_rounds=30, tree_method="hist", n_jobs=4, random_state=SEED)
        model.fit(X_train_encoded, y_train, eval_set=[(X_validation_encoded, y_validation)], verbose=False)

        probabilities = model.predict_proba(X_validation_encoded)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        validation_f1 = f1_score(y_validation, predictions, zero_division=0)
        validation_accuracy = accuracy_score(y_validation, predictions)
        best_round = model.best_iteration + 1

        xgb_curves[(depth, rate)] = model.evals_result()
        xgb_results.append({"depth": depth, "learning_rate": rate, "best_round": best_round, "validation_f1": validation_f1, "validation_accuracy": validation_accuracy})

        print(f"Depth: {depth}, Learning rate: {rate}, Best round: {best_round}, Validation F1: {validation_f1:.4f}")

        if best_xgb is None or validation_f1 > best_xgb["f1"]:
            best_xgb = {"depth": depth, "learning_rate": rate, "rounds": best_round, "f1": validation_f1}

print("\nBest XGBoost settings:")
print(best_xgb)

display(pd.DataFrame(xgb_results).sort_values("validation_f1", ascending=False))

# Plot validation log-loss for the selected model
best_xgb_history = xgb_curves[(best_xgb["depth"], best_xgb["learning_rate"])]["validation_0"]["logloss"]

plt.figure(figsize=(10, 5))
plt.plot(range(1, len(best_xgb_history) + 1), best_xgb_history)
plt.xlabel("Boosting round")
plt.ylabel("Validation log-loss")
plt.title("XGBoost Early Stopping")
plt.grid(alpha=0.3)
plt.show()

# Refit using training and validation data
positive_weight = (y_fit == 0).sum() / max((y_fit == 1).sum(), 1)

xgb_final = XGBClassifier(n_estimators=best_xgb["rounds"], learning_rate=best_xgb["learning_rate"], max_depth=best_xgb["depth"], min_child_weight=1, subsample=0.85, colsample_bytree=0.9, gamma=0.1, reg_lambda=1.0, scale_pos_weight=positive_weight, objective="binary:logistic", eval_metric="logloss", tree_method="hist", n_jobs=4, random_state=SEED)
xgb_final.fit(X_fit_encoded, y_fit)

xgb_probabilities = xgb_final.predict_proba(X_test_encoded)[:, 1]
xgb_predictions = (xgb_probabilities >= 0.5).astype(int)

xgb_accuracy = accuracy_score(y_test, xgb_predictions)
xgb_precision = precision_score(y_test, xgb_predictions, zero_division=0)
xgb_recall = recall_score(y_test, xgb_predictions, zero_division=0)
xgb_f1 = f1_score(y_test, xgb_predictions, zero_division=0)

print("\nXGBoost Test Results")
print(f"Accuracy:  {xgb_accuracy:.4f}")
print(f"Precision: {xgb_precision:.4f}")
print(f"Recall:    {xgb_recall:.4f}")
print(f"F1 Score:  {xgb_f1:.4f}")

# Confusion matrix
xgb_cm = confusion_matrix(y_test, xgb_predictions)

plt.figure(figsize=(5, 4))
plt.imshow(xgb_cm, cmap="Blues")
plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Not Listed", "Listed"])
plt.yticks([0, 1], ["Not Listed", "Listed"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, xgb_cm[i, j], ha="center", va="center")

plt.colorbar()
plt.show()

# Feature importance
xgb_importance = pd.Series(xgb_final.feature_importances_, index=final_preprocessor.get_feature_names_out()).sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))
xgb_importance.sort_values().plot(kind="barh")
plt.xlabel("Feature Importance")
plt.title("Top 10 XGBoost Features")
plt.grid(axis="x", alpha=0.3)
plt.show()

# Final Model Comparison
comparison = pd.DataFrame([
    {"Model": "Naive Bayes", "Accuracy": 0.0733, "Precision": 0.0141, "Recall": 1.0000, "F1": 0.0278},
    {"Model": "Decision Tree", "Accuracy": 0.9019, "Precision": 0.0556, "Recall": 0.4000, "F1": 0.0976},
    {"Model": "Logistic Regression", "Accuracy": 0.7376, "Precision": 0.0452, "Recall": 0.9333, "F1": 0.0862},
    {"Model": "AdaBoost", "Accuracy": 0.7164, "Precision": 0.0419, "Recall": 0.9333, "F1": 0.0802},
    {"Model": "Gradient Boosting", "Accuracy": gb_accuracy, "Precision": gb_precision, "Recall": gb_recall, "F1": gb_f1},
    {"Model": "XGBoost", "Accuracy": xgb_accuracy, "Precision": xgb_precision, "Recall": xgb_recall, "F1": xgb_f1}
])

display(comparison.sort_values("F1", ascending=False).round(4))

# Compare all evaluation metrics
comparison.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(12, 6), ylim=(0, 1), rot=25)

plt.ylabel("Score")
plt.title("Comparison of Classification Models")
plt.legend(loc="upper right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Compare F1 scores
f1_comparison = comparison.sort_values("F1", ascending=True)

plt.figure(figsize=(9, 5))
plt.barh(f1_comparison["Model"], f1_comparison["F1"])
plt.xlabel("F1 Score")
plt.title("F1 Score Comparison Across Models")
plt.grid(axis="x", alpha=0.3)
plt.show()

best_model = comparison.loc[comparison["F1"].idxmax()]

print("\nFINAL MODEL COMPARISON")
print(f"Best model by F1 score: {best_model['Model']}")
print(f"Accuracy:  {best_model['Accuracy']:.4f}")
print(f"Precision: {best_model['Precision']:.4f}")
print(f"Recall:    {best_model['Recall']:.4f}")
print(f"F1 Score:  {best_model['F1']:.4f}")

print("\nCONCLUSION")
print("The models demonstrate different trade-offs between accuracy, precision, and recall.")
print("Accuracy alone is insufficient because the dataset is highly imbalanced.")
print("F1 score provides a more balanced measure of precision and recall.")
print("The results should be interpreted cautiously because the held-out test set contains few positive examples.")
print("The models predict PHL catalog listing status, not actual planetary habitability or the presence of life.")
print("A planet not listed by the PHL criteria should not automatically be considered uninhabitable.")
