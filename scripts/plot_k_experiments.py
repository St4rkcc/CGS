import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


DATASETS = ("mix", "agriculture", "cs", "legal")
DATASET_LABELS = {
    "mix": "Mix (legacy)",
    "agriculture": "Agriculture",
    "cs": "CS",
    "legal": "Legal",
}
BEST_LABEL_POSITIONS = {
    "mix": (150, 71.5),
    "agriculture": (325, 55.8),
    "cs": (100, 73.0),
    "legal": (100, 66.5),
}
METRICS = (
    "Comprehensiveness",
    "Diversity",
    "Empowerment",
    "Overall Winner",
)
STYLES = {
    "Comprehensiveness": {"color": "#0072B2", "marker": "o", "linestyle": "-"},
    "Diversity": {"color": "#E69F00", "marker": "s", "linestyle": "--"},
    "Empowerment": {"color": "#009E73", "marker": "^", "linestyle": "-."},
    "Overall Winner": {"color": "#D55E00", "marker": "D", "linestyle": ":"},
}


def load_results(
    artifacts_root: Path, legacy_mix_file: Path
) -> dict[str, list[dict]]:
    results = {}
    for dataset in DATASETS:
        if dataset == "mix":
            payload = json.loads(legacy_mix_file.read_text(encoding="utf-8"))
            rows = [
                {
                    "dataset": dataset,
                    "source": payload["source"],
                    **row,
                }
                for row in payload["results"]
            ]
            results[dataset] = sorted(rows, key=lambda row: row["k"])
            continue
        rows = []
        experiment_root = artifacts_root / dataset / "k-experiments"
        for metrics_path in sorted(experiment_root.glob("k-*/evaluation/metrics.json")):
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            k = int(metrics_path.parents[1].name.removeprefix("k-"))
            completed = int(payload["completed"])
            expected = int(payload["expected"])
            if completed != expected:
                raise RuntimeError(
                    f"Incomplete evaluation: {dataset}, k={k}, "
                    f"completed={completed}, expected={expected}"
                )
            row = {"dataset": dataset, "source": "current-cgsrag", "k": k}
            for metric in METRICS:
                row[metric] = float(payload["metrics"][metric]["percentage"])
            rows.append(row)
        if not rows:
            raise FileNotFoundError(f"No k-experiment metrics found for {dataset}")
        results[dataset] = sorted(rows, key=lambda row: row["k"])
    return results


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )


def plot_results(results: dict[str, list[dict]], output_dir: Path) -> None:
    configure_style()
    fig, axes_grid = plt.subplots(2, 2, figsize=(7.1, 4.8), sharey=True)
    axes = axes_grid.ravel()

    for panel_index, (axis, dataset) in enumerate(zip(axes, DATASETS)):
        rows = results[dataset]
        k_values = [row["k"] for row in rows]
        for metric in METRICS:
            axis.plot(
                k_values,
                [row[metric] for row in rows],
                label=metric,
                linewidth=1.45,
                markersize=4.0,
                markeredgewidth=0.65,
                markerfacecolor="white",
                **STYLES[metric],
            )

        best_overall = max(rows, key=lambda row: row["Overall Winner"])
        axis.scatter(
            [best_overall["k"]],
            [best_overall["Overall Winner"]],
            s=42,
            facecolors="none",
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )
        axis.annotate(
            f"best k={best_overall['k']}",
            (best_overall["k"], best_overall["Overall Winner"]),
            xytext=BEST_LABEL_POSITIONS[dataset],
            textcoords="data",
            ha="center",
            va="center",
            fontsize=6.8,
            arrowprops={
                "arrowstyle": "-",
                "color": "#555555",
                "linewidth": 0.6,
                "shrinkA": 2,
                "shrinkB": 4,
            },
        )

        axis.set_title(
            f"({chr(97 + panel_index)}) {DATASET_LABELS[dataset]}", pad=4
        )
        axis.set_xlabel("Number of communities (k)")
        axis.set_xticks(k_values)
        axis.tick_params(axis="x", rotation=45)
        axis.set_ylim(45, 90)
        axis.yaxis.set_major_locator(MultipleLocator(10))
        axis.yaxis.set_minor_locator(MultipleLocator(5))
        axis.grid(axis="y", which="major", color="#D9D9D9", linewidth=0.6)
        axis.grid(axis="y", which="minor", color="#EEEEEE", linewidth=0.4)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_ylabel("Candidate win rate (%)")
    axes[2].set_ylabel("Candidate win rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.3,
    )
    fig.subplots_adjust(
        left=0.08, right=0.995, bottom=0.105, top=0.88, wspace=0.12, hspace=0.48
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg"):
        fig.savefig(output_dir / f"k_sensitivity.{extension}", bbox_inches="tight")
    fig.savefig(output_dir / "k_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(results: dict[str, list[dict]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "k_sensitivity_data.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=("dataset", "source", "k", *METRICS)
        )
        writer.writeheader()
        for dataset in DATASETS:
            writer.writerows(results[dataset])


def write_caption(results: dict[str, list[dict]], output_dir: Path) -> None:
    best = {
        dataset: max(rows, key=lambda row: row["Overall Winner"])
        for dataset, rows in results.items()
    }
    caption = (
        "Sensitivity to the number of communities k across four datasets. "
        "The best Overall Winner rates occur at "
        f"k={best['mix']['k']} on Mix ({best['mix']['Overall Winner']:.1f}%), "
        f"k={best['agriculture']['k']} on Agriculture "
        f"({best['agriculture']['Overall Winner']:.1f}%), "
        f"k={best['cs']['k']} on CS ({best['cs']['Overall Winner']:.1f}%), and "
        f"k={best['legal']['k']} on Legal "
        f"({best['legal']['Overall Winner']:.1f}%). "
        "Mix uses the legacy values reported in Figure 4 of the original paper, "
        "whereas the other datasets use the current fixed-KG CGSRAG workflow. "
        "Each current-workflow point is computed from 125 completed pairwise "
        "evaluations; no error bars are shown because only one evaluation run "
        "is available."
    )
    (output_dir / "k_sensitivity_caption.txt").write_text(caption, encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Plot k-experiment evaluation results")
    parser.add_argument(
        "--artifacts-root", type=Path, default=project_root / "artifacts"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=project_root / "figures" / "k-experiments"
    )
    parser.add_argument(
        "--legacy-mix-file",
        type=Path,
        default=project_root / "configs" / "legacy_mix_k_metrics.json",
    )
    args = parser.parse_args()

    results = load_results(args.artifacts_root, args.legacy_mix_file)
    plot_results(results, args.output_dir)
    write_csv(results, args.output_dir)
    write_caption(results, args.output_dir)
    print(f"K-experiment figure written to: {args.output_dir}")


if __name__ == "__main__":
    main()
