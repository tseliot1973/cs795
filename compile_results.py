"""Summarize the three held-out probe evaluations produced by train_probes.sh."""

import argparse
import json
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt


def read_runs(directory):
    paths = sorted(directory.glob("c2_layer_*/training_metadata.json"))
    if len(paths) == 0:
        raise ValueError(f"No probe result files found in {directory}.")
    runs = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    runs.sort(key=lambda item: item[1]["encoder"]["layer"])
    reference = runs[0][1]
    if len({run["encoder"]["layer"] for _, run in runs}) != len(runs):
        raise ValueError("Each result file must represent a different layer.")

    split_fields = (
        "few_shot_input_indices", "train_input_indices", "test_input_indices",
    )
    all_indices = [index for field in split_fields for index in reference[field]]
    if any(type(index) is not int or index < 1 for index in all_indices):
        raise ValueError("Input indices must be positive, one-based integers.")
    if len(all_indices) != len(set(all_indices)):
        raise ValueError("The demonstrations, training set, or test set repeat input indices.")
    for path, run in runs:
        for field in ("classes", "task", "input_sha256", "few_shot", *split_fields):
            if run[field] != reference[field]:
                raise ValueError(f"{path} differs in {field}.")
        for field in ("model", "pooling", "max_packets", "max_tokens", "activation_dtype"):
            if run["encoder"][field] != reference["encoder"][field]:
                raise ValueError(f"{path} differs in encoder.{field}.")
        for field in ("split_by", "test_size", "seed", "epochs"):
            if run["training"][field] != reference["training"][field]:
                raise ValueError(f"{path} differs in training.{field}.")
        if run["training"]["test_sessions"] != len(run["test_input_indices"]):
            raise ValueError(f"{path} has inconsistent test counts.")
    return runs


def threshold_metrics(matrix):
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Expected a 2 × 2 confusion matrix.")
    (tn, fp), (fn, tp) = matrix
    if any(type(count) is not int or count < 0 for count in (tn, fp, fn, tp)):
        raise ValueError("Confusion matrix counts must be nonnegative integers.")
    if not (tn + fp and fn + tp):
        raise ValueError("The test set must contain both classes.")
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "balanced_accuracy": (tpr + tn / (tn + fp)) / 2,
        "tpr": tpr,
        "fpr": fpr,
        "precision": tp / (tp + fp) if tp + fp else None,
        "confusion_matrix": matrix,
    }


def summarize_probes(runs):
    summaries = []
    expected_counts = None
    for path, run in runs:
        metrics = run["metrics"]
        if not metrics:
            raise ValueError(f"{path} contains no held-out metrics.")
        row = threshold_metrics(metrics["confusion_matrix"])
        counts = [sum(values) for values in row["confusion_matrix"]]
        if sum(counts) != len(run["test_input_indices"]):
            raise ValueError(f"{path} has a confusion matrix with the wrong test count.")
        if expected_counts is not None and counts != expected_counts:
            raise ValueError(f"{path} has different held-out class counts.")
        expected_counts = counts
        row.update(
            method=f"Probe layer {run['encoder']['layer']}",
            layer=run["encoder"]["layer"],
            roc_auc=metrics["roc_auc"],
            average_precision=metrics["average_precision"],
        )
        summaries.append(row)
    return summaries


def print_table(rows):
    columns = (
        ("Accuracy", "accuracy"), ("Bal. acc.", "balanced_accuracy"),
        ("TPR", "tpr"), ("FPR", "fpr"), ("Precision", "precision"),
        ("ROC AUC", "roc_auc"), ("Avg. precision", "average_precision"),
    )
    print("| Method | " + " | ".join(title for title, _ in columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for row in rows:
        values = []
        for _, key in columns:
            value = row.get(key)
            values.append("—" if value is None else f"{value:.4f}")
        print("| " + " | ".join([row["method"], *values]) + " |")


def plot_metrics(rows, output: Optional[Path] = None, title: str = "Probe Performance: ROC AUC & Average Precision by Layer"):
    """Generate line charts of ROC AUC and Average Precision with layers on x-axis."""
    if len(rows) == 0:
        print("Skipping chart generation (no data).")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, 
                 fontsize=14, fontweight="bold")
    
    metrics_to_plot = [
        ("roc_auc", "ROC AUC"),
        ("average_precision", "Average Precision"),
    ]
    
    # Sort rows by layer for consistent x-axis ordering
    sorted_rows = sorted(rows, key=lambda r: r["layer"])
    layers = [str(row["layer"]) for row in sorted_rows]
    
    for ax_idx, (metric_key, metric_title) in enumerate(metrics_to_plot):
        ax = axes[ax_idx]
        
        values = [row.get(metric_key) for row in sorted_rows]
        
        ax.plot(layers, values, 
               marker="o",
               markersize=10,
               linewidth=2.5,
               color="steelblue")
        
        ax.set_xlabel("Layer", fontsize=11)
        ax.set_ylabel(metric_title, fontsize=11)
        ax.set_title(metric_title, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.8, 1.0])
    
    plt.tight_layout()
    if output is not None:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Chart saved to {output}")
    else:
        plt.show()


def report(runs, rows, output):
    reference = runs[0][1]
    result = {
        "model": reference["encoder"]["model"],
        "task": reference["task"],
        "classes": reference["classes"],
        "input_sha256": reference["input_sha256"],
        "split_by": reference["training"]["split_by"],
        "test_sessions": len(reference["test_input_indices"]),
        "results": rows,
    }
    if output is not None:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(f"Model: {result['model']}")
    print(f"Held-out sessions: {result['test_sessions']} ({result['split_by']} split)")
    print(f"Class order (negative, positive): {', '.join(result['classes'])}\n")
    print_table(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, default=Path("probe_results"))
    parser.add_argument("--output", type=Path, help="Also write the report to a new JSON file.")
    parser.add_argument("--chart", type=Path, help="Generate a line chart and save to this PNG file.")
    parser.add_argument("--chart-title", type=str, default="Probe Performance: ROC AUC & Average Precision by Layer",
                        help="Title for the chart.")
    args = parser.parse_args()
    try:
        runs = read_runs(args.probe_dir)
        rows = summarize_probes(runs)
        report(runs, rows, args.output)
        if args.chart:
            plot_metrics(rows, args.chart, args.chart_title)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
