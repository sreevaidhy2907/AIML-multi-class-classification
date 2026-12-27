"""
analyze_results.py

Analyzes the three dataset-specific metrics files:

    outputs/
    ├── animals/
    │   └── metrics.csv
    ├── butterflies/
    │   └── metrics.csv
    └── imagenet10/
        └── metrics.csv

The script:
    1. Reads all three metrics.csv files.
    2. Adds the dataset name.
    3. Validates and cleans the CSV columns.
    4. Combines all experiments into one CSV.
    5. Finds the best model for each dataset.
    6. Calculates the overall model ranking.
    7. Calculates dataset-level summaries.
    8. Creates Accuracy, Macro-F1 and Weighted-F1 plots.

Run from src:

    python analyze_results.py
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# Paths
# ==========================================================

# analyze_results.py is inside:
# AIML_final_project/src/
#
# Therefore parents[1] points to:
# AIML_final_project/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs"

DATASET_NAMES = [
    "animals",
    "butterflies",
    "imagenet10",
]

ANALYSIS_DIR = OUTPUT_DIR / "analysis"

ANALYSIS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ==========================================================
# Load one metrics.csv
# ==========================================================

def load_dataset_metrics(dataset_name):
    """
    Load one dataset's metrics.csv.

    Expected location:

        outputs/<dataset_name>/metrics.csv
    """

    metrics_path = (
        OUTPUT_DIR
        / dataset_name
        / "metrics.csv"
    )

    if not metrics_path.exists():
        print(
            f"WARNING: metrics.csv not found for "
            f"{dataset_name}:"
        )
        print(metrics_path)
        return None

    print(
        f"Reading {dataset_name}: "
        f"{metrics_path}"
    )

    df = pd.read_csv(metrics_path)

    # ------------------------------------------------------
    # Clean column names
    # ------------------------------------------------------

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    if "DatasetModel" in df.columns and "Model" not in df.columns:
        df = df.rename(
            columns={
                "DatasetModel": "Model"
            }
        )

    # ------------------------------------------------------
    # Validate required columns
    # ------------------------------------------------------

    required_columns = [
        "Model",
        "Accuracy",
        "Macro_F1",
        "Weighted_F1",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"\n{metrics_path} is missing columns: "
            f"{missing_columns}\n"
            f"Columns found: {list(df.columns)}"
        )

    # ------------------------------------------------------
    # Add dataset name
    # ------------------------------------------------------

    # The parent folder is the authoritative dataset name.
    df["Dataset"] = dataset_name

    # ------------------------------------------------------
    # Clean text columns
    # ------------------------------------------------------

    df["Dataset"] = (
        df["Dataset"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["Model"] = (
        df["Model"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # ------------------------------------------------------
    # Convert metrics to numeric
    # ------------------------------------------------------

    metric_columns = [
        "Accuracy",
        "Macro_F1",
        "Weighted_F1",
    ]

    for column in metric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # ------------------------------------------------------
    # Check for invalid metric values
    # ------------------------------------------------------

    if df[metric_columns].isna().any().any():
        raise ValueError(
            f"\nInvalid metric value found in:\n"
            f"{metrics_path}"
        )

    # ------------------------------------------------------
    # Check metric ranges
    # ------------------------------------------------------

    for column in metric_columns:
        if not df[column].between(0, 1).all():
            raise ValueError(
                f"\n{column} contains values outside "
                f"the expected [0, 1] range in:\n"
                f"{metrics_path}"
            )

    # ------------------------------------------------------
    # Keep only required columns
    # ------------------------------------------------------

    df = df[
        [
            "Dataset",
            "Model",
            "Accuracy",
            "Macro_F1",
            "Weighted_F1",
        ]
    ]

    return df


# ==========================================================
# Load all datasets
# ==========================================================

frames = []

for dataset_name in DATASET_NAMES:

    dataset_df = load_dataset_metrics(
        dataset_name
    )

    if dataset_df is not None:
        frames.append(dataset_df)


if not frames:
    raise FileNotFoundError(
        "\nNo dataset metrics files were found.\n\n"
        "Expected:\n"
        "outputs/animals/metrics.csv\n"
        "outputs/butterflies/metrics.csv\n"
        "outputs/imagenet10/metrics.csv"
    )


# ==========================================================
# Combine datasets
# ==========================================================

df = pd.concat(
    frames,
    ignore_index=True,
)


# ==========================================================
# Remove duplicate Dataset + Model rows
# ==========================================================

# If a metrics.csv contains the same model more than once,
# keep the last occurrence in that CSV.
df = df.drop_duplicates(
    subset=[
        "Dataset",
        "Model",
    ],
    keep="last",
)


# ==========================================================
# Sort results
# ==========================================================

df = df.sort_values(
    [
        "Dataset",
        "Accuracy",
    ],
    ascending=[
        True,
        False,
    ],
).reset_index(drop=True)


# ==========================================================
# Save combined metrics
# ==========================================================

combined_path = (
    ANALYSIS_DIR
    / "combined_metrics.csv"
)

df.to_csv(
    combined_path,
    index=False,
)

print(
    "\nCombined metrics saved to:"
)
print(combined_path)


# ==========================================================
# Print all results
# ==========================================================

print("\n" + "=" * 75)
print("ALL MODEL RESULTS")
print("=" * 75)

print(
    df.to_string(index=False)
)


# ==========================================================
# Best model per dataset
# ==========================================================

best_indices = (
    df.groupby("Dataset")["Accuracy"]
    .idxmax()
)

best_by_dataset = (
    df.loc[best_indices]
    .sort_values("Dataset")
    .reset_index(drop=True)
)


best_path = (
    ANALYSIS_DIR
    / "best_model_by_dataset.csv"
)

best_by_dataset.to_csv(
    best_path,
    index=False,
)


print("\n" + "=" * 75)
print("BEST MODEL BY DATASET")
print("=" * 75)

print(
    best_by_dataset[
        [
            "Dataset",
            "Model",
            "Accuracy",
            "Macro_F1",
            "Weighted_F1",
        ]
    ].to_string(index=False)
)


# ==========================================================
# Overall model ranking
# ==========================================================

overall = (
    df.groupby("Model")
    .agg(
        Mean_Accuracy=(
            "Accuracy",
            "mean",
        ),
        Mean_Macro_F1=(
            "Macro_F1",
            "mean",
        ),
        Mean_Weighted_F1=(
            "Weighted_F1",
            "mean",
        ),
        Datasets_Evaluated=(
            "Dataset",
            "nunique",
        ),
    )
    .reset_index()
)


# Equal-weight average of:
# Accuracy + Macro F1 + Weighted F1
overall["Overall_Score"] = (
    overall["Mean_Accuracy"]
    + overall["Mean_Macro_F1"]
    + overall["Mean_Weighted_F1"]
) / 3


overall = overall.sort_values(
    "Overall_Score",
    ascending=False,
).reset_index(drop=True)


overall_path = (
    ANALYSIS_DIR
    / "overall_model_ranking.csv"
)

overall.to_csv(
    overall_path,
    index=False,
)


print("\n" + "=" * 75)
print("OVERALL MODEL RANKING")
print("=" * 75)

print(
    overall.to_string(index=False)
)


# ==========================================================
# Dataset summary
# ==========================================================

dataset_summary = (
    df.groupby("Dataset")
    .agg(
        Mean_Accuracy=(
            "Accuracy",
            "mean",
        ),
        Best_Accuracy=(
            "Accuracy",
            "max",
        ),
        Mean_Macro_F1=(
            "Macro_F1",
            "mean",
        ),
        Best_Macro_F1=(
            "Macro_F1",
            "max",
        ),
        Mean_Weighted_F1=(
            "Weighted_F1",
            "mean",
        ),
        Best_Weighted_F1=(
            "Weighted_F1",
            "max",
        ),
        Models_Evaluated=(
            "Model",
            "nunique",
        ),
    )
    .reset_index()
)


dataset_summary_path = (
    ANALYSIS_DIR
    / "dataset_summary.csv"
)

dataset_summary.to_csv(
    dataset_summary_path,
    index=False,
)


print("\n" + "=" * 75)
print("DATASET SUMMARY")
print("=" * 75)

print(
    dataset_summary.to_string(index=False)
)


# ==========================================================
# Plot helper
# ==========================================================

def create_comparison_plot(
    metric,
    ylabel,
    filename,
):
    """
    Create a grouped bar chart.

    x-axis = model
    bars   = datasets
    y-axis = selected metric
    """

    pivot = df.pivot(
        index="Model",
        columns="Dataset",
        values=metric,
    )

    # Preferred model order for the project.
    preferred_order = [
        "alexnet",
        "vgg16",
        "resnet18",
        "resnet34",
        "seresnet50",
        "convnext_tiny",
    ]

    ordered_models = [
        model
        for model in preferred_order
        if model in pivot.index
    ]

    remaining_models = [
        model
        for model in pivot.index
        if model not in ordered_models
    ]

    pivot = pivot.loc[
        ordered_models
        + remaining_models
    ]

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 7),
    )

    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)

    ax.set_title(
        f"{ylabel} Comparison Across Datasets"
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.tick_params(
        axis="x",
        rotation=30,
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    ax.legend(
        title="Dataset"
    )

    plt.tight_layout()

    plot_path = (
        ANALYSIS_DIR
        / filename
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved plot: {plot_path}"
    )


# ==========================================================
# Create comparison plots
# ==========================================================

create_comparison_plot(
    metric="Accuracy",
    ylabel="Accuracy",
    filename="accuracy_comparison.png",
)

create_comparison_plot(
    metric="Macro_F1",
    ylabel="Macro F1",
    filename="macro_f1_comparison.png",
)

create_comparison_plot(
    metric="Weighted_F1",
    ylabel="Weighted F1",
    filename="weighted_f1_comparison.png",
)


# ==========================================================
# Average metric plot
# ==========================================================

average_metrics = (
    overall[
        [
            "Model",
            "Mean_Accuracy",
            "Mean_Macro_F1",
            "Mean_Weighted_F1",
        ]
    ]
    .set_index("Model")
)


ax = average_metrics.plot(
    kind="bar",
    figsize=(12, 7),
)

ax.set_xlabel("Model")
ax.set_ylabel("Average Score")

ax.set_title(
    "Average Performance Across All Datasets"
)

ax.set_ylim(
    0,
    1.05,
)

ax.tick_params(
    axis="x",
    rotation=30,
)

ax.grid(
    axis="y",
    alpha=0.3,
)

plt.tight_layout()

average_plot_path = (
    ANALYSIS_DIR
    / "average_model_performance.png"
)

plt.savefig(
    average_plot_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(
    f"Saved plot: {average_plot_path}"
)


# ==========================================================
# Final summary
# ==========================================================

print("\n" + "=" * 75)
print("ANALYSIS COMPLETE")
print("=" * 75)

print(
    f"\nAnalysis files are available in:\n"
    f"{ANALYSIS_DIR}"
)

print("\nGenerated files:")

for path in sorted(
    ANALYSIS_DIR.iterdir()
):

    if path.is_file():
        print(
            f"  - {path.name}"
        )