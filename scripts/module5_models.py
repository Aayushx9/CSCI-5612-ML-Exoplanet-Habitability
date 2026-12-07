"""Reproducible, leakage-aware Module 5 experiments for the exoplanet project.

Run from any working directory with::

    py scripts/module5_models.py

Inputs are read relative to the project root. The script writes the shared
train/validation/test evaluation to data/module5_results.json and the figures
used by the site to assets/m5/.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "exoplanets_raw.csv"
HWC_PATH = ROOT / "data" / "hwc_full.csv"
RESULTS_PATH = ROOT / "data" / "module5_results.json"
FIGURE_DIR = ROOT / "assets" / "m5"
SEED = 42

NUMERIC_FEATURES = ["disc_year", "sy_dist", "S_METALLICITY", "S_AGE"]
CATEGORICAL_FEATURES = ["discoverymethod"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXCLUDED_FEATURES = {
    "P_HABITABLE": "the target itself",
    "P_HABZONE_OPT, P_HABZONE_CON": "direct components of the catalog's zone classification",
    "P_ESI, P_TYPE, P_TYPE_TEMP": "catalog-derived summaries of the target-related physical measurements",
    "pl_orbper, pl_rade, pl_bmasse, pl_eqt": "planet properties used in or closely tied to the catalog's orbit-and-size criteria",
    "st_teff, st_rad, st_mass": "stellar properties used to estimate irradiation and habitable-zone boundaries",
    "size_class, temp_zone, is_borderline_massive": "derived columns that encode excluded physical measurements",
    "pl_name, hostname": "identifiers; hostname is retained only to keep entire planetary systems in one split",
}

BG = "#0b0f1a"
PANEL = "#131a2b"
LINE = "#2a3552"
TEXT = "#e9e7e1"
DIM = "#9aa3bd"
GOLD = "#e8a33d"
TEAL = "#4a95a0"
RUST = "#c1502e"
PURPLE = "#9b87c8"

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": LINE,
        "xtick.color": DIM,
        "ytick.color": DIM,
        "grid.color": LINE,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titlecolor": TEXT,
        "legend.facecolor": PANEL,
        "legend.edgecolor": LINE,
    }
)


def json_value(value):
    """Convert NumPy and pandas scalars into JSON-safe Python values."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def load_labeled_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join the project NASA snapshot to the PHL labels and star fields."""
    if not RAW_PATH.exists() or not HWC_PATH.exists():
        raise FileNotFoundError(
            "Required inputs are missing. Expected data/exoplanets_raw.csv and data/hwc_full.csv."
        )

    nasa = pd.read_csv(RAW_PATH)
    hwc = pd.read_csv(
        HWC_PATH,
        low_memory=False,
        usecols=[
            "P_NAME",
            "P_HABITABLE",
            "P_ESI",
            "P_HABZONE_OPT",
            "P_HABZONE_CON",
            "S_AGE",
            "S_METALLICITY",
        ],
    )
    if nasa["pl_name"].duplicated().any() or hwc["P_NAME"].duplicated().any():
        raise ValueError("Planet names must be unique in both source files before merging.")

    for column in ["S_AGE", "S_METALLICITY"]:
        hwc[column] = pd.to_numeric(hwc[column], errors="coerce")

    merged = nasa.merge(
        hwc,
        left_on="pl_name",
        right_on="P_NAME",
        how="inner",
        validate="one_to_one",
    )
    labeled = merged.loc[merged["P_HABITABLE"].notna()].copy()
    labeled["phl_listed"] = (labeled["P_HABITABLE"] > 0).astype(int)
    labeled = labeled.reset_index(drop=True)
    return nasa, hwc, labeled


def make_preprocessor() -> ColumnTransformer:
    """Fit imputers, scaling, and one-hot encoding on training rows only."""
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def score_probabilities(y_true, probabilities) -> dict:
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "predictions": predictions,
    }


def selection_key(scores: dict, simplicity: float = 0.0) -> tuple:
    """All tuning uses validation positive-class F1, with deterministic ties."""
    return (scores["f1"], scores["recall"], scores["accuracy"], -simplicity)


def confusion_plot(cm, title, filename):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    image = ax.imshow(cm, cmap=plt.cm.GnBu, vmin=0)
    ax.set_xticks([0, 1], ["Not listed", "Listed"])
    ax.set_yticks([0, 1], ["Not listed", "Listed"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(title)
    for row in range(2):
        for col in range(2):
            color = TEXT if cm[row, col] >= cm.max() * 0.45 else BG
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", color=color, fontsize=14)
    fig.colorbar(image, ax=ax, label="Planets")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_concept_diagrams():
    """Create explanatory diagrams; these are conceptual, not measured results."""
    # Gradient boosting: each new small tree corrects the remaining errors.
    fig, ax = plt.subplots(figsize=(10.5, 3.5))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    boxes = [
        (0.2, "Starting\nguess", "one simple score", DIM),
        (2.25, "Find the\nmisses", "negative loss gradient", RUST),
        (4.3, "Fit a small\ntree", "learn the correction", TEAL),
        (6.35, "Add a small\nstep", "learning rate × correction", GOLD),
        (8.4, "Repeat", "new errors guide the next tree", PURPLE),
    ]
    for x, title, detail, color in boxes:
        rect = FancyBboxPatch(
            (x, 1.1), 1.55, 1.45, boxstyle="round,pad=0.08,rounding_size=0.08",
            linewidth=1.5, edgecolor=color, facecolor=PANEL,
        )
        ax.add_patch(rect)
        ax.text(x + 0.775, 2.08, title, ha="center", va="center", fontsize=12, weight="bold", color=color)
        ax.text(x + 0.775, 1.45, detail, ha="center", va="center", fontsize=8.5, wrap=True, color=TEXT)
    for left in [1.78, 3.83, 5.88, 7.93]:
        ax.add_patch(FancyArrowPatch((left, 1.82), (left + 0.37, 1.82), arrowstyle="-|>", mutation_scale=14, color=DIM, linewidth=1.2))
    ax.text(5.25, 3.1, "A sequence of modest corrections becomes one stronger prediction", ha="center", color=GOLD, fontsize=12)
    ax.text(5.25, 0.45, "For squared-error regression, the correction direction is the ordinary residual; for classification, it is a loss-based gradient.", ha="center", color=DIM, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "gb_stagewise_diagram.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # A schematic illustration of shrinkage. It is explicitly labelled as a concept.
    steps = np.arange(0, 11)
    target = 1 - np.exp(-0.52 * steps)
    fast = 1 - np.exp(-0.9 * steps)
    slow = 1 - np.exp(-0.25 * steps)
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    ax.plot(steps, target, color=GOLD, marker="o", label="larger learning-rate steps")
    ax.plot(steps, fast, color=RUST, linestyle="--", label="larger rate: quick fit, less gradual")
    ax.plot(steps, slow, color=TEAL, linestyle="--", label="smaller rate: slower, more stages")
    ax.set_xlabel("Number of boosting stages (illustrative)")
    ax.set_ylabel("Illustrative progress toward a target")
    ax.set_title("Learning rate controls the size of each correction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.18)
    ax.text(0.02, -0.25, "Conceptual illustration only; the curves are not project measurements.", transform=ax.transAxes, color=DIM, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "gb_learning_rate_diagram.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # The XGBoost objective as fit quality plus penalties for complex trees/weights.
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    objective_boxes = [
        (0.4, "Prediction error", "How far predictions are\nfrom training labels", TEAL),
        (3.7, "Tree-size penalty", "γ × number of leaves\nDiscourages extra splits", GOLD),
        (7.0, "Weight penalty", "λ × squared leaf weights\nDiscourages extreme scores", RUST),
    ]
    for x, heading, detail, color in objective_boxes:
        rect = FancyBboxPatch((x, 1.05), 2.45, 1.45, boxstyle="round,pad=0.1", linewidth=1.5, edgecolor=color, facecolor=PANEL)
        ax.add_patch(rect)
        ax.text(x + 1.225, 2.05, heading, ha="center", va="center", color=color, fontsize=12, weight="bold")
        ax.text(x + 1.225, 1.45, detail, ha="center", va="center", color=TEXT, fontsize=9)
    ax.text(3.05, 1.8, "+", ha="center", va="center", fontsize=22, color=DIM)
    ax.text(6.35, 1.8, "+", ha="center", va="center", fontsize=22, color=DIM)
    ax.text(5.1, 3.2, "Training objective = fit the labels + pay a cost for unnecessary complexity", ha="center", color=GOLD, fontsize=12)
    ax.text(5.1, 0.42, "Regularization makes a complicated tree earn its extra complexity by improving the fit enough.", ha="center", color=DIM, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "xgb_regularized_objective.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Conceptual training and early-stopping path.
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    ax.set_xlim(0, 9.2)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    stages = [
        (0.35, "Train rows", "fit candidate\nsplits", DIM),
        (2.55, "Score splits", "loss reduction\nminus penalties", TEAL),
        (4.75, "Grow useful\nbranches", "regularized tree\nupdates", GOLD),
        (6.95, "Check held-out\nvalidation", "stop when progress\nlevels off", RUST),
    ]
    for x, heading, detail, color in stages:
        rect = FancyBboxPatch((x, 1.15), 1.75, 1.4, boxstyle="round,pad=0.08", linewidth=1.5, edgecolor=color, facecolor=PANEL)
        ax.add_patch(rect)
        ax.text(x + 0.875, 2.05, heading, ha="center", va="center", color=color, fontsize=11, weight="bold")
        ax.text(x + 0.875, 1.48, detail, ha="center", va="center", color=TEXT, fontsize=8.5)
    for x in [2.12, 4.32, 6.52]:
        ax.add_patch(FancyArrowPatch((x, 1.85), (x + 0.38, 1.85), arrowstyle="-|>", mutation_scale=14, color=DIM, linewidth=1.2))
    ax.text(4.6, 3.15, "Efficient fitting comes from reusing sorted data and growing trees in parallel where possible", ha="center", color=GOLD, fontsize=11)
    ax.text(4.6, 0.48, "Early stopping watches validation loss; the final test partition remains untouched until scoring.", ha="center", color=DIM, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "xgb_training_path.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_results_figures(results: dict, models: dict, curves: dict, feature_names: list[str]):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    gb_params = results["models"]["Gradient Boosting"]["selected_parameters"]
    gb_depth = gb_params["max_depth"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for learning_rate, color in zip([0.03, 0.1, 0.2], [TEAL, GOLD, RUST]):
        curve = curves["gb"][(gb_depth, learning_rate)]
        x = np.arange(1, len(curve["f1"]) + 1)
        axes[0].plot(x, curve["f1"], color=color, label=f"learning rate {learning_rate:g}")
        axes[1].plot(x, curve["accuracy"], color=color, label=f"learning rate {learning_rate:g}")
    axes[0].axvline(gb_params["n_estimators"], color=DIM, linestyle=":", linewidth=1)
    axes[0].set_xlabel("Boosting stages")
    axes[0].set_ylabel("Validation F1 (PHL-listed class)")
    axes[0].set_title(f"Validation F1 by stage (tree depth {gb_depth})")
    axes[1].set_xlabel("Boosting stages")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Validation accuracy by stage")
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "gb_validation_curves.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    lr_values = [0.03, 0.1, 0.2]
    depth_values = [1, 2, 3]
    gb_matrix = np.array(
        [
            [results["tuning"]["gradient_boosting"][f"lr={lr:g}|depth={depth}"]["best_validation_f1"] for lr in lr_values]
            for depth in depth_values
        ]
    )
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    image = ax.imshow(gb_matrix, cmap="YlGnBu", vmin=0, vmax=max(0.05, float(gb_matrix.max())))
    ax.set_xticks(range(len(lr_values)), [f"{v:g}" for v in lr_values])
    ax.set_yticks(range(len(depth_values)), [str(v) for v in depth_values])
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Tree max depth")
    ax.set_title("Gradient Boosting: validation F1 across tuned settings")
    for row in range(gb_matrix.shape[0]):
        for col in range(gb_matrix.shape[1]):
            ax.text(col, row, f"{gb_matrix[row, col]:.3f}", ha="center", va="center", color=TEXT)
    fig.colorbar(image, ax=ax, label="Validation F1")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "gb_tuning_grid.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    for label, filename in [
        ("Gradient Boosting", "gb_confusion_matrix.png"),
        ("XGBoost", "xgb_confusion_matrix.png"),
    ]:
        confusion_plot(results["models"][label]["test_confusion_matrix"], f"{label}: held-out test set", filename)

    comparison_names = [
        "Naive Bayes",
        "Decision Tree",
        "Logistic Regression",
        "AdaBoost",
        "Gradient Boosting",
        "XGBoost",
    ]
    max_count = max(
        int(np.asarray(results["models"][name]["test_confusion_matrix"]).max())
        for name in comparison_names
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    image = None
    for ax, name in zip(axes.flat, comparison_names):
        cm = np.asarray(results["models"][name]["test_confusion_matrix"])
        image = ax.imshow(cm, cmap=plt.cm.GnBu, vmin=0, vmax=max_count)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1], ["Not listed", "Listed"], fontsize=8)
        ax.set_yticks([0, 1], ["", ""])
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_ylabel("")
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_aspect("equal")
        for row in range(2):
            for col in range(2):
                color = TEXT if cm[row, col] >= max_count * 0.45 else BG
                ax.text(col, row, str(cm[row, col]), ha="center", va="center", color=color, fontsize=10)
    fig.suptitle("All six classifiers on the same held-out test planets", color=GOLD, fontsize=13)
    fig.text(0.055, 0.5, "Actual (top: not listed; bottom: listed)", rotation=90, ha="center", va="center", color=TEXT, fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.88, top=0.87, bottom=0.11, wspace=0.42, hspace=0.42)
    color_axis = fig.add_axes([0.91, 0.2, 0.018, 0.62])
    fig.colorbar(image, cax=color_axis, label="Planet count")
    fig.savefig(FIGURE_DIR / "six_model_confusion_matrices.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    def plot_importance(model, filename, title):
        importances = np.asarray(model.feature_importances_, dtype=float)
        order = np.argsort(importances)[-10:]
        names = [feature_names[i].replace("numeric__", "").replace("categorical__", "") for i in order]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.barh(names, importances[order], color=TEAL)
        ax.set_xlabel("Split-based feature importance")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.18)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=170, bbox_inches="tight")
        plt.close(fig)

    plot_importance(models["Gradient Boosting"], "gb_feature_importance.png", "Gradient Boosting: most-used predictors")
    plot_importance(models["XGBoost"], "xgb_feature_importance.png", "XGBoost: most-used predictors")

    # Show the two requested XGBoost tuning dimensions using validation F1.
    xgb_rates = [0.03, 0.1, 0.2]
    xgb_depths = [1, 2, 3]
    xgb_grid = results["tuning"]["xgboost"]
    xgb_matrix = np.array(
        [[xgb_grid[f"lr={lr:g}|depth={depth}"]["best_validation_f1"] for lr in xgb_rates] for depth in xgb_depths]
    )
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    image = ax.imshow(xgb_matrix, cmap="YlOrBr", vmin=0, vmax=max(0.05, float(xgb_matrix.max())))
    ax.set_xticks(range(len(xgb_rates)), [f"{v:g}" for v in xgb_rates])
    ax.set_yticks(range(len(xgb_depths)), [str(v) for v in xgb_depths])
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Maximum tree depth")
    ax.set_title("XGBoost: validation F1 across tuned settings")
    for row in range(xgb_matrix.shape[0]):
        for col in range(xgb_matrix.shape[1]):
            ax.text(col, row, f"{xgb_matrix[row, col]:.3f}", ha="center", va="center", color=TEXT)
    fig.colorbar(image, ax=ax, label="Validation F1")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "xgb_tuning_grid.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Validation log-loss records the complete early-stopping path for the selected trial.
    xgb_best = results["models"]["XGBoost"]["validation_curve"]
    rounds = [row["round"] for row in xgb_best]
    logloss = [row["logloss"] for row in xgb_best]
    val_accuracy = [row["accuracy"] for row in xgb_best]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    axes[0].plot(rounds, logloss, color=TEAL, linewidth=1.5)
    axes[0].axvline(results["models"]["XGBoost"]["selected_parameters"]["n_estimators"], color=GOLD, linestyle="--", label="selected stopping round")
    axes[0].set_xlabel("Boosting round")
    axes[0].set_ylabel("Validation log loss")
    axes[0].set_title("XGBoost validation loss during early stopping")
    axes[0].legend(fontsize=8)
    axes[1].plot(rounds, val_accuracy, color=GOLD, linewidth=1.5)
    axes[1].set_xlabel("Boosting round")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Validation accuracy as trees are added")
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "xgb_validation_curves.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Direct, common-test-set AdaBoost / Gradient Boosting comparison.
    compare_names = ["AdaBoost", "Gradient Boosting"]
    metric_names = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metric_names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, (name, color) in enumerate(zip(compare_names, [DIM, GOLD])):
        result = results["models"][name]
        values = [result["test_metrics"][metric] for metric in metric_names]
        bars = ax.bar(x + (i - 0.5) * width, values, width, label=name, color=color)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.018, f"{value:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [name.title() for name in metric_names])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Held-out test score")
    ax.set_title("Re-evaluated boosting models on the same test planets")
    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "gb_vs_adaboost.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # A raw-data view for the plain-language conclusion.
    temp = pd.DataFrame(results["population"]["host_temperature_by_label"])
    if not temp.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        labels = temp["label"].tolist()
        medians = temp["median_kelvin"].tolist()
        counts = temp["n_with_temperature"].tolist()
        bars = ax.bar(labels, medians, color=[DIM, TEAL, GOLD])
        for bar, median, count in zip(bars, medians, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, median + 70, f"{median:,.0f} K\nn={count}", ha="center", color=TEXT, fontsize=9)
        ax.set_ylabel("Median host-star surface temperature (K)")
        ax.set_title("Host-star temperatures by Habitable Worlds Catalog label")
        ax.grid(axis="y", alpha=0.18)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "host_star_temperature_by_label.png", dpi=170, bbox_inches="tight")
        plt.close(fig)


def descriptive_results(nasa: pd.DataFrame, labeled: pd.DataFrame) -> dict:
    """Summaries for the introduction and conclusions from existing source rows."""
    method_counts = nasa["discoverymethod"].value_counts().to_dict()
    radius_bins = pd.cut(
        nasa["pl_rade"],
        bins=[0, 1.25, 2, 6, 15, np.inf],
        labels=["≤1.25 Earth radii", "1.25–2", "2–6", "6–15", ">15"],
        include_lowest=True,
    ).value_counts(sort=False)

    host_temp = []
    for code, label in [(0, "Not listed"), (1, "Conservative sample"), (2, "Optimistic sample")]:
        values = labeled.loc[labeled["P_HABITABLE"] == code, "st_teff"].dropna()
        host_temp.append(
            {
                "label": label,
                "n_with_temperature": int(len(values)),
                "median_kelvin": float(values.median()) if len(values) else None,
                "mean_kelvin": float(values.mean()) if len(values) else None,
            }
        )

    star_type_bins = pd.cut(
        labeled["st_teff"],
        bins=[0, 3900, 5200, 6000, np.inf],
        labels=["M-like (<3,900 K)", "K-like (3,900–5,200 K)", "G-like (5,200–6,000 K)", "F/A-like (>6,000 K)"],
        include_lowest=True,
    )
    prevalence = []
    for label, group in labeled.assign(stellar_temperature_group=star_type_bins).dropna(subset=["stellar_temperature_group"]).groupby("stellar_temperature_group", observed=False):
        positive = int(group["phl_listed"].sum())
        prevalence.append(
            {
                "group": str(label),
                "n_assessed": int(len(group)),
                "n_hwc_labeled": positive,
                "share_hwc_labeled": float(positive / len(group)) if len(group) else 0.0,
            }
        )

    class_profiles = []
    for code, label in [(1, "Conservative sample"), (2, "Optimistic sample")]:
        sample = labeled.loc[labeled["P_HABITABLE"] == code]
        record = {"label": label, "n": int(len(sample))}
        for column in ["pl_rade", "pl_bmasse", "pl_eqt", "st_teff", "P_ESI", "S_AGE", "S_METALLICITY"]:
            if column in sample:
                record[f"n_{column}"] = int(sample[column].notna().sum())
                record[f"median_{column}"] = float(sample[column].median()) if sample[column].notna().any() else None
        class_profiles.append(record)

    stellar_attributes_by_label = []
    for code, label in [(0, "Not listed"), (1, "Conservative sample"), (2, "Optimistic sample")]:
        sample = labeled.loc[labeled["P_HABITABLE"] == code]
        record = {"label": label, "n": int(len(sample))}
        for column in ["S_AGE", "S_METALLICITY"]:
            values = sample[column].dropna()
            record[f"n_{column}"] = int(len(values))
            record[f"median_{column}"] = float(values.median()) if len(values) else None
        stellar_attributes_by_label.append(record)

    paired = nasa[["pl_orbper", "pl_eqt"]].dropna()
    mass_period_radius = nasa.dropna(subset=["pl_rade", "pl_orbper", "pl_bmasse", "hostname"]).copy()
    mass_period_radius = mass_period_radius[
        (mass_period_radius[["pl_rade", "pl_orbper", "pl_bmasse"]] > 0).all(axis=1)
    ]
    x_log = np.log10(mass_period_radius[["pl_rade", "pl_orbper"]])
    y_log = np.log10(mass_period_radius["pl_bmasse"])
    groups = mass_period_radius["hostname"].astype(str).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_idx, test_idx = next(splitter.split(x_log, y_log, groups))
    mass_model = LinearRegression().fit(x_log.iloc[fit_idx], y_log.iloc[fit_idx])
    mass_pred = mass_model.predict(x_log.iloc[test_idx])
    mass_true = y_log.iloc[test_idx]
    mass_rmse = float(mean_squared_error(mass_true, mass_pred) ** 0.5)
    mass_regression = {
        "n_complete": int(len(mass_period_radius)),
        "n_train": int(len(fit_idx)),
        "n_test": int(len(test_idx)),
        "test_rmse_log10": mass_rmse,
        "test_mae_log10": float(mean_absolute_error(mass_true, mass_pred)),
        "test_r2": float(r2_score(mass_true, mass_pred)),
        "typical_rmse_factor": float(10**mass_rmse),
        "seed": SEED,
        "grouped_by_host": True,
    }

    prior_train = pd.read_csv(ROOT / "data" / "train_set.csv")
    mass_train = prior_train.dropna(subset=["pl_rade", "pl_bmasse"]).copy()
    mass = mass_train["pl_bmasse"].to_numpy()
    radius_formula = np.where(
        mass < 2.04,
        1.008 * mass**0.279,
        np.where(mass < 131.6, 0.808 * mass**0.589, 17.74 * mass**-0.044),
    )
    formula_curve_count = int((np.abs(mass_train["pl_rade"].to_numpy() - radius_formula) / mass_train["pl_rade"].to_numpy() < 0.01).sum())

    return {
        "snapshot_rows": int(len(nasa)),
        "snapshot_year_min": int(nasa["disc_year"].min()),
        "snapshot_year_max": int(nasa["disc_year"].max()),
        "labeled_rows": int(len(labeled)),
        "target_counts": {"not_listed": int((labeled["phl_listed"] == 0).sum()), "listed": int((labeled["phl_listed"] == 1).sum())},
        "phl_class_counts": {"not_listed": int((labeled["P_HABITABLE"] == 0).sum()), "conservative": int((labeled["P_HABITABLE"] == 1).sum()), "optimistic": int((labeled["P_HABITABLE"] == 2).sum())},
        "matched_without_hwc_label": int(len(nasa) - len(labeled)),
        "method_counts": {str(key): int(value) for key, value in method_counts.items()},
        "radius_bin_counts": {str(key): int(value) for key, value in radius_bins.items()},
        "radius_n": int(nasa["pl_rade"].notna().sum()),
        "radius_median": float(nasa["pl_rade"].median()),
        "mass_n": int(nasa["pl_bmasse"].notna().sum()),
        "mass_median": float(nasa["pl_bmasse"].median()),
        "mass_q25": float(nasa["pl_bmasse"].quantile(0.25)),
        "mass_q75": float(nasa["pl_bmasse"].quantile(0.75)),
        "period_temperature_spearman": float(paired.corr(method="spearman").iloc[0, 1]),
        "period_temperature_n": int(len(paired)),
        "year_counts": {str(int(year)): int(count) for year, count in nasa.groupby("disc_year").size().items()},
        "habitable_zone_counts": {
            "optimistic_flag": int((labeled["P_HABZONE_OPT"] == 1).sum()) if "P_HABZONE_OPT" in labeled else None,
            "conservative_flag": int((labeled["P_HABZONE_CON"] == 1).sum()) if "P_HABZONE_CON" in labeled else None,
        },
        "host_temperature_by_label": host_temp,
        "stellar_attributes_by_label": stellar_attributes_by_label,
        "star_temperature_groups": prevalence,
        "phl_positive_profiles": class_profiles,
        "mass_radius_period_regression": mass_regression,
        "mass_radius_formula_curve": {
            "count_with_both": int(len(mass_train)),
            "within_one_percent": formula_curve_count,
            "share": float(formula_curve_count / len(mass_train)) if len(mass_train) else None,
        },
    }


def main():
    warnings.filterwarnings("ignore", message=".*use_label_encoder.*")
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.ensemble._weight_boosting")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    nasa, hwc, labeled = load_labeled_data()
    if not set(FEATURES).issubset(labeled.columns):
        raise ValueError(f"One or more selected predictors are missing: {FEATURES}")

    X = labeled[FEATURES].copy()
    y = labeled["phl_listed"].to_numpy(dtype=int)
    groups = labeled["hostname"].astype(str).to_numpy()

    # Use one outer fifth as the final test. Split the remaining four fifths
    # into train and validation using a second group-stratified split. The
    # preselected outer fold keeps the rare positive class reasonably balanced
    # (it is selected by label counts alone, before any model is fitted).
    grouped_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [test_fold for _, test_fold in grouped_cv.split(X, y, groups)]
    test_idx = np.asarray(folds[2])
    remaining_idx = np.setdiff1d(np.arange(len(labeled)), test_idx)
    validation_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    validation_folds = [
        fold
        for _, fold in validation_cv.split(
            X.iloc[remaining_idx], y[remaining_idx], groups[remaining_idx]
        )
    ]
    validation_idx = remaining_idx[np.asarray(validation_folds[1])]
    fit_idx = np.setdiff1d(remaining_idx, validation_idx)
    train_groups = set(groups[fit_idx])
    validation_groups = set(groups[validation_idx])
    test_groups = set(groups[test_idx])
    assert not (train_groups & validation_groups or train_groups & test_groups or validation_groups & test_groups)
    assert not (set(labeled.iloc[fit_idx]["pl_name"]) & set(labeled.iloc[validation_idx]["pl_name"]))
    assert not (set(labeled.iloc[fit_idx]["pl_name"]) & set(labeled.iloc[test_idx]["pl_name"]))
    assert not (set(labeled.iloc[validation_idx]["pl_name"]) & set(labeled.iloc[test_idx]["pl_name"]))
    host_system_overlap_checks = {
        "train_validation": len(train_groups & validation_groups),
        "train_test": len(train_groups & test_groups),
        "validation_test": len(validation_groups & test_groups),
    }
    planet_name_overlap_checks = {
        "train_validation": len(set(labeled.iloc[fit_idx]["pl_name"]) & set(labeled.iloc[validation_idx]["pl_name"])),
        "train_test": len(set(labeled.iloc[fit_idx]["pl_name"]) & set(labeled.iloc[test_idx]["pl_name"])),
        "validation_test": len(set(labeled.iloc[validation_idx]["pl_name"]) & set(labeled.iloc[test_idx]["pl_name"])),
    }
    assert all(count == 0 for count in host_system_overlap_checks.values())
    assert all(count == 0 for count in planet_name_overlap_checks.values())

    X_train, y_train = X.iloc[fit_idx], y[fit_idx]
    X_validation, y_validation = X.iloc[validation_idx], y[validation_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    w_train = compute_sample_weight(class_weight="balanced", y=y_train)
    train_preprocessor = make_preprocessor().fit(X_train)
    X_train_encoded = train_preprocessor.transform(X_train)
    X_validation_encoded = train_preprocessor.transform(X_validation)
    tuning_feature_names = train_preprocessor.get_feature_names_out().tolist()

    models = {}
    model_results = {}
    tuning = {"gradient_boosting": {}, "xgboost": {}}
    curves = {"gb": {}}
    validation_scores = {}

    # Naive Bayes: equal prior gives the rare catalog-positive class a fair prior.
    best_nb = None
    for smoothing in [1e-11, 1e-9, 1e-7, 1e-5]:
        candidate = GaussianNB(priors=[0.5, 0.5], var_smoothing=smoothing)
        candidate.fit(X_train_encoded, y_train)
        score = score_probabilities(y_validation, candidate.predict_proba(X_validation_encoded)[:, 1])
        key = selection_key(score, smoothing)
        if best_nb is None or key > best_nb[0]:
            best_nb = (key, candidate, {"var_smoothing": smoothing}, score)
    model_results["Naive Bayes"] = {"selected_parameters": best_nb[2], "validation_metrics": {k: best_nb[3][k] for k in ["accuracy", "precision", "recall", "f1"]}}
    validation_scores["Naive Bayes"] = best_nb[3]

    # Decision tree: vary both depth and minimum leaf size.
    best_tree = None
    for depth in [2, 3, 5, None]:
        for leaf in [2, 5, 10]:
            candidate = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=SEED)
            candidate.fit(X_train_encoded, y_train)
            score = score_probabilities(y_validation, candidate.predict_proba(X_validation_encoded)[:, 1])
            complexity = (depth if depth is not None else 20) + leaf / 100
            key = selection_key(score, complexity)
            if best_tree is None or key > best_tree[0]:
                best_tree = (key, candidate, {"max_depth": depth, "min_samples_leaf": leaf}, score)
    model_results["Decision Tree"] = {"selected_parameters": best_tree[2], "validation_metrics": {k: best_tree[3][k] for k in ["accuracy", "precision", "recall", "f1"]}}
    validation_scores["Decision Tree"] = best_tree[3]

    # Logistic regression: vary regularization on the same standardized inputs.
    best_logistic = None
    for c_value in [0.01, 0.1, 1.0, 10.0]:
        candidate = LogisticRegression(C=c_value, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=SEED)
        candidate.fit(X_train_encoded, y_train)
        score = score_probabilities(y_validation, candidate.predict_proba(X_validation_encoded)[:, 1])
        key = selection_key(score, c_value)
        if best_logistic is None or key > best_logistic[0]:
            best_logistic = (key, candidate, {"C": c_value, "class_weight": "balanced"}, score)
    model_results["Logistic Regression"] = {"selected_parameters": best_logistic[2], "validation_metrics": {k: best_logistic[3][k] for k in ["accuracy", "precision", "recall", "f1"]}}
    validation_scores["Logistic Regression"] = best_logistic[3]

    # AdaBoost re-run using the original module's decision-stump base estimator.
    best_ada = None
    for learning_rate in [0.03, 0.1, 0.3]:
        for n_estimators in [50, 150, 300]:
            candidate = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                random_state=SEED,
            )
            candidate.fit(X_train_encoded, y_train, sample_weight=w_train)
            score = score_probabilities(y_validation, candidate.predict_proba(X_validation_encoded)[:, 1])
            simplicity = n_estimators * learning_rate
            key = selection_key(score, simplicity)
            if best_ada is None or key > best_ada[0]:
                best_ada = (key, candidate, {"n_estimators": n_estimators, "learning_rate": learning_rate, "base_tree_max_depth": 1}, score)
    model_results["AdaBoost"] = {"selected_parameters": best_ada[2], "validation_metrics": {k: best_ada[3][k] for k in ["accuracy", "precision", "recall", "f1"]}}
    validation_scores["AdaBoost"] = best_ada[3]

    # Scikit-learn Gradient Boosting: validation F1 at every stage chooses both
    # learning rate, tree depth, and the number of stages (early-stop selection).
    best_gb = None
    for max_depth in [1, 2, 3]:
        for learning_rate in [0.03, 0.1, 0.2]:
            candidate = GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_samples_leaf=3,
                random_state=SEED,
            )
            candidate.fit(X_train_encoded, y_train, sample_weight=w_train)
            curve_f1 = []
            curve_accuracy = []
            best_stage = None
            for stage, probabilities in enumerate(candidate.staged_predict_proba(X_validation_encoded), start=1):
                stage_scores = score_probabilities(y_validation, probabilities[:, 1])
                curve_f1.append(stage_scores["f1"])
                curve_accuracy.append(stage_scores["accuracy"])
                key = selection_key(stage_scores, stage + max_depth * 1000)
                if best_stage is None or key > best_stage[0]:
                    best_stage = (key, stage, stage_scores)
            curves["gb"][(max_depth, learning_rate)] = {"f1": curve_f1, "accuracy": curve_accuracy}
            grid_key = f"lr={learning_rate:g}|depth={max_depth}"
            tuning["gradient_boosting"][grid_key] = {
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "best_n_estimators": int(best_stage[1]),
                "best_validation_f1": float(best_stage[2]["f1"]),
                "validation_accuracy_at_best_f1": float(best_stage[2]["accuracy"]),
            }
            combo_key = selection_key(best_stage[2], best_stage[1] + max_depth * 1000)
            if best_gb is None or combo_key > best_gb[0]:
                best_gb = (combo_key, {"learning_rate": learning_rate, "max_depth": max_depth, "n_estimators": best_stage[1], "min_samples_leaf": 3}, best_stage[2])
    model_results["Gradient Boosting"] = {
        "selected_parameters": best_gb[1],
        "validation_metrics": {k: best_gb[2][k] for k in ["accuracy", "precision", "recall", "f1"]},
    }
    validation_scores["Gradient Boosting"] = best_gb[2]

    # XGBoost: use the installed XGBoost 3.x sklearn API. Early stopping is a
    # constructor parameter; validation data enters through eval_set in fit().
    negative_positive_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    best_xgb = None
    for max_depth in [1, 2, 3]:
        for learning_rate in [0.03, 0.1, 0.2]:
            candidate = XGBClassifier(
                n_estimators=400,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=1,
                subsample=0.85,
                colsample_bytree=0.9,
                gamma=0.1,
                reg_lambda=1.0,
                scale_pos_weight=negative_positive_ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                early_stopping_rounds=30,
                tree_method="hist",
                n_jobs=4,
                random_state=SEED,
        )
            candidate.fit(X_train_encoded, y_train, eval_set=[(X_validation_encoded, y_validation)], verbose=False)
            score = score_probabilities(y_validation, candidate.predict_proba(X_validation_encoded)[:, 1])
            best_round = int(candidate.best_iteration + 1)
            grid_key = f"lr={learning_rate:g}|depth={max_depth}"
            tuning["xgboost"][grid_key] = {
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "best_n_estimators": best_round,
                "best_validation_f1": float(score["f1"]),
                "validation_accuracy": float(score["accuracy"]),
                "best_validation_logloss": float(candidate.best_score),
            }
            complexity = best_round + max_depth * 1000
            key = selection_key(score, complexity)
            if best_xgb is None or key > best_xgb[0]:
                best_xgb = (
                    key,
                    {
                        "learning_rate": learning_rate,
                        "max_depth": max_depth,
                        "n_estimators": best_round,
                        "early_stopping_rounds": 30,
                        "subsample": 0.85,
                        "colsample_bytree": 0.9,
                        "gamma": 0.1,
                        "reg_lambda": 1.0,
                        "scale_pos_weight": negative_positive_ratio,
                    },
                    score,
                    candidate,
                )
    selected_xgb_model = best_xgb[3]
    xgb_eval_history = selected_xgb_model.evals_result()["validation_0"]["logloss"]
    best_round = best_xgb[1]["n_estimators"]
    stride = max(1, math.ceil(best_round / 60))
    curve_rounds = list(range(1, best_round + 1, stride))
    if curve_rounds[-1] != best_round:
        curve_rounds.append(best_round)
    xgb_validation_curve = []
    for round_number in curve_rounds:
        round_predictions = selected_xgb_model.predict(X_validation_encoded, iteration_range=(0, round_number))
        xgb_validation_curve.append(
            {
                "round": int(round_number),
                "logloss": float(xgb_eval_history[round_number - 1]),
                "accuracy": float(accuracy_score(y_validation, round_predictions)),
            }
        )
    model_results["XGBoost"] = {
        "selected_parameters": best_xgb[1],
        "validation_metrics": {k: best_xgb[2][k] for k in ["accuracy", "precision", "recall", "f1"]},
        "validation_curve": xgb_validation_curve,
    }
    validation_scores["XGBoost"] = best_xgb[2]

    # Final refit: after selection, combine train + validation and refit all
    # preprocessing there. The untouched host-held-out test is scored once.
    fit_validation_idx = np.concatenate([fit_idx, validation_idx])
    X_fit_validation = X.iloc[fit_validation_idx]
    y_fit_validation = y[fit_validation_idx]
    final_preprocessor = make_preprocessor().fit(X_fit_validation)
    X_fit_validation_encoded = final_preprocessor.transform(X_fit_validation)
    X_test_encoded = final_preprocessor.transform(X_test)
    final_feature_names = final_preprocessor.get_feature_names_out().tolist()
    final_weights = compute_sample_weight(class_weight="balanced", y=y_fit_validation)
    positive_weight = float((y_fit_validation == 0).sum() / max((y_fit_validation == 1).sum(), 1))

    final_models = {
        "Naive Bayes": GaussianNB(priors=[0.5, 0.5], var_smoothing=best_nb[2]["var_smoothing"]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=best_tree[2]["max_depth"],
            min_samples_leaf=best_tree[2]["min_samples_leaf"],
            class_weight="balanced",
            random_state=SEED,
        ),
        "Logistic Regression": LogisticRegression(
            C=best_logistic[2]["C"], class_weight="balanced", max_iter=3000, solver="liblinear", random_state=SEED
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
            n_estimators=best_ada[2]["n_estimators"],
            learning_rate=best_ada[2]["learning_rate"],
            random_state=SEED,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=best_gb[1]["n_estimators"],
            learning_rate=best_gb[1]["learning_rate"],
            max_depth=best_gb[1]["max_depth"],
            min_samples_leaf=best_gb[1]["min_samples_leaf"],
            random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=best_xgb[1]["n_estimators"],
            learning_rate=best_xgb[1]["learning_rate"],
            max_depth=best_xgb[1]["max_depth"],
            min_child_weight=1,
            subsample=0.85,
            colsample_bytree=0.9,
            gamma=0.1,
            reg_lambda=1.0,
            scale_pos_weight=positive_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=4,
            random_state=SEED,
        ),
    }

    for name, model in final_models.items():
        if name in ["Naive Bayes", "Decision Tree", "Logistic Regression"]:
            model.fit(X_fit_validation_encoded, y_fit_validation)
        else:
            model.fit(X_fit_validation_encoded, y_fit_validation, sample_weight=final_weights) if name != "XGBoost" else model.fit(X_fit_validation_encoded, y_fit_validation)

        probabilities = model.predict_proba(X_test_encoded)[:, 1]
        scores = score_probabilities(y_test, probabilities)
        predictions = scores.pop("predictions")
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        report = classification_report(y_test, predictions, labels=[0, 1], target_names=["not_listed", "listed"], output_dict=True, zero_division=0)
        model_results[name].update(
            {
                "test_metrics": scores,
                "test_confusion_matrix": cm.tolist(),
                "test_class_metrics": {
                    label: {metric: float(report[label][metric]) for metric in ["precision", "recall", "f1-score"]}
                    | {"support": int(report[label]["support"])}
                    for label in ["not_listed", "listed"]
                },
                "validation_metrics": {k: float(v) for k, v in model_results[name]["validation_metrics"].items()},
            }
        )
        if hasattr(model, "feature_importances_") and name in ["Gradient Boosting", "XGBoost"]:
            importances = np.asarray(model.feature_importances_, dtype=float)
            order = np.argsort(importances)[::-1][:10]
            model_results[name]["top_feature_importances"] = [
                {"feature": final_feature_names[index], "importance": float(importances[index])}
                for index in order
                if importances[index] > 0
            ]
        models[name] = model

    # Convert selected sklearn parameter values (None included) to JSON-safe values.
    for model_info in model_results.values():
        for key, value in list(model_info["selected_parameters"].items()):
            model_info["selected_parameters"][key] = json_value(value)

    split_info = {}
    for name, indices in [("train", fit_idx), ("validation", validation_idx), ("test", test_idx), ("final_fit_train_plus_validation", fit_validation_idx)]:
        subset = labeled.iloc[indices]
        split_info[name] = {
            "rows": int(len(subset)),
            "positive": int(subset["phl_listed"].sum()),
            "negative": int((subset["phl_listed"] == 0).sum()),
            "host_systems": int(subset["hostname"].nunique()),
        }

    sample = labeled.iloc[fit_idx][["pl_name"] + FEATURES + ["phl_listed"]].sample(
        n=min(5, len(fit_idx)), random_state=SEED
    )
    sample_rows = [
        {str(column): json_value(value) for column, value in row.items()}
        for row in sample.to_dict(orient="records")
    ]

    # Add actual hyperparameter tuning information to each boosting section.
    gb_grid_selected = model_results["Gradient Boosting"]["selected_parameters"]
    gb_tuning_table = []
    for grid in tuning["gradient_boosting"].values():
        gb_tuning_table.append(grid)
    xgb_tuning_table = list(tuning["xgboost"].values())
    for name, selected, table in [
        ("Gradient Boosting", gb_grid_selected, gb_tuning_table),
        ("XGBoost", model_results["XGBoost"]["selected_parameters"], xgb_tuning_table),
    ]:
        for row in table:
            row["selected"] = (
                row["learning_rate"] == selected["learning_rate"]
                and row["max_depth"] == selected["max_depth"]
                and row["best_n_estimators"] == selected["n_estimators"]
            )

    population = descriptive_results(nasa, labeled)
    results = {
        "metadata": {
            "generated_on": date.today().isoformat(),
            "random_seed": SEED,
            "python_package_versions": {"scikit_learn": sklearn.__version__, "xgboost": __import__("xgboost").__version__},
            "target_definition": "phl_listed=1 when HWC P_HABITABLE is 1 (conservative) or 2 (optimistic); phl_listed=0 means P_HABITABLE is 0 (not listed by these criteria), not confirmed uninhabitable.",
            "evaluation_metric_for_tuning": "positive-class F1 at a fixed 0.50 probability threshold; test metrics are computed once after model selection.",
            "feature_columns": FEATURES,
            "excluded_features": EXCLUDED_FEATURES,
            "preprocessing": "Median imputation plus missingness indicators for numeric inputs; most-frequent imputation and one-hot encoding for discovery method; numeric scaling. All transformations are fitted using training rows only during validation tuning.",
            "common_model_protocol": "All six models use the same target, five raw predictor columns, preprocessing recipe, train/validation/test row indices, final train-plus-validation refit rows, held-out test rows, and fixed 0.50 test decision threshold. Preprocessing is fitted on training rows during validation tuning, then refitted on the same combined training-plus-validation rows for every final model. Model-specific class-imbalance treatment and estimator settings are documented on the XGBoost page.",
            "model_specific_exceptions": {
                "Naive Bayes": "GaussianNB for mixed continuous and one-hot inputs; equal class priors; validation-selected var_smoothing.",
                "Decision Tree": "class_weight=balanced; max_depth and min_samples_leaf selected on validation data.",
                "Logistic Regression": "class_weight=balanced; C selected on validation data.",
                "AdaBoost": "decision-stump base estimator; balanced per-row sample weights; learning_rate and n_estimators selected on validation data.",
                "Gradient Boosting": "balanced per-row sample weights; learning_rate, max_depth, and stage count selected on validation data.",
                "XGBoost": "scale_pos_weight from fitting labels; validation log-loss early stopping and validation F1 model selection.",
            },
            "split_method": "StratifiedGroupKFold with seed 42: one outer fold is held for final testing, then a four-fold split of the remaining rows reserves one fold for validation and uses three folds for fitting. Group is host star, keeping each planetary system in one partition.",
            "decision_threshold": 0.5,
            "source_snapshot": "The local NASA pscomppars pull and PHL HWC CSV already present in this project workspace; no data refresh is performed by this script.",
        },
        "dataset": {
            "nasa_rows": int(len(nasa)),
            "phl_rows": int(len(hwc)),
            "matched_labeled_rows": int(len(labeled)),
            "rows_without_phl_assessment": int(len(nasa) - len(labeled)),
            "target_counts": {"not_listed": int((y == 0).sum()), "listed": int((y == 1).sum())},
            "feature_missing_counts": {feature: int(labeled[feature].isna().sum()) for feature in FEATURES},
            "splits": split_info,
            "host_system_overlap_checks": host_system_overlap_checks,
            "planet_name_overlap_checks": planet_name_overlap_checks,
            "sample_rows_from_training_partition": sample_rows,
        },
        "population": population,
        "tuning": tuning,
        "models": model_results,
    }

    # Add validation metrics to tuning plots/results after the main dictionaries exist.
    for name, score in validation_scores.items():
        results["models"][name]["validation_metrics"] = {k: float(score[k]) for k in ["accuracy", "precision", "recall", "f1"]}

    make_concept_diagrams()
    make_results_figures(results, models, curves, final_feature_names)

    RESULTS_PATH.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    comparison = pd.DataFrame(
        [
            {
                "model": name,
                "accuracy": info["test_metrics"]["accuracy"],
                "precision": info["test_metrics"]["precision"],
                "recall": info["test_metrics"]["recall"],
                "f1": info["test_metrics"]["f1"],
                "true_negative": info["test_confusion_matrix"][0][0],
                "false_positive": info["test_confusion_matrix"][0][1],
                "false_negative": info["test_confusion_matrix"][1][0],
                "true_positive": info["test_confusion_matrix"][1][1],
            }
            for name, info in model_results.items()
        ]
    )
    comparison.to_csv(ROOT / "data" / "module5_six_model_comparison.csv", index=False)

    print("Inputs:", len(nasa), "NASA rows;", len(labeled), "PHL-assessed matches;", int(y.sum()), "positive labels")
    print("Split sizes:", json.dumps(split_info, sort_keys=True))
    print("Host-system overlap by partition pair:", json.dumps(host_system_overlap_checks, sort_keys=True))
    print("Planet-name overlap by partition pair:", json.dumps(planet_name_overlap_checks, sort_keys=True))
    print("Tuning metric: validation positive-class F1 at probability threshold 0.50")
    print("Final metrics (all models share the same held-out host-disjoint test set):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Gradient Boosting selected:", model_results["Gradient Boosting"]["selected_parameters"])
    print("XGBoost selected:", model_results["XGBoost"]["selected_parameters"])
    print("Wrote", RESULTS_PATH.relative_to(ROOT))
    print("Wrote figures to", FIGURE_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
