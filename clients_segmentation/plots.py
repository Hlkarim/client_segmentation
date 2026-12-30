import json
from pathlib import Path

from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from clients_segmentation.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

app = typer.Typer()

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_clustering_selection(clustering_metrics: dict, out_path: Path) -> None:
    """Plot Silhouette comparison (RFM baseline vs KMeans vs GMM) and KMeans elbow."""
    km = clustering_metrics["kmeans"]
    gmm = clustering_metrics["gaussian_mixture"]
    rfm = clustering_metrics["rfm_baseline"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(
        [d["k"] for d in km],
        [d["silhouette_train"] for d in km],
        marker="o",
        linewidth=2,
        label="KMeans (train)",
    )
    axes[0].plot(
        [d["k"] for d in km],
        [d["silhouette_test"] for d in km],
        marker="o",
        linestyle="--",
        label="KMeans (test)",
    )
    axes[0].plot(
        [d["k"] for d in gmm],
        [d["silhouette_train"] for d in gmm],
        marker="s",
        linewidth=2,
        label="GMM (train)",
    )
    axes[0].plot(
        [d["k"] for d in gmm],
        [d["silhouette_test"] for d in gmm],
        marker="s",
        linestyle="--",
        label="GMM (test)",
    )
    axes[0].axhline(
        rfm["silhouette_test"],
        color="gray",
        linestyle=":",
        linewidth=1.8,
        label=f"RFM Baseline (k=4, test={rfm['silhouette_test']:.3f})",
    )
    axes[0].set_title("Silhouette score selon k")
    axes[0].set_xlabel("Nombre de clusters (k)")
    axes[0].set_ylabel("Silhouette")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        [d["k"] for d in km],
        [d["inertia"] for d in km],
        marker="o",
        linewidth=2,
        color="#2a6f97",
    )
    axes[1].set_title("Méthode du coude (KMeans)")
    axes[1].set_xlabel("Nombre de clusters (k)")
    axes[1].set_ylabel("Inertie (trainingCost)")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_roc_curves(roc_data: dict, churn_metrics: dict, out_path: Path) -> None:
    """Plot ROC curves for all churn baselines, ML models, and cluster-ablation models."""
    auc_map = {m["model"]: m["roc_auc"] for m in churn_metrics["models"]}

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Aléatoire (AUC = 0.500)")

    for name, curve in roc_data.items():
        if name == "Baseline_Majority":
            continue
        auc = auc_map.get(name, 0.0)
        ls = "--" if "Baseline" in name or "+Clusters" in name else "-"
        lw = 2.0 if name == churn_metrics["best_model"]["best_model_name"] else 1.5
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            linestyle=ls,
            linewidth=lw,
            label=f"{name} (AUC = {auc:.3f})",
        )

    ax.set_title("Courbes ROC — Prédiction de churn à 90 jours (test: 2011-09-10)")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR / Rappel)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_model_comparison(churn_metrics: dict, out_path: Path) -> None:
    """Bar chart comparing ROC-AUC, F1, Recall, and training time."""
    df = pd.DataFrame(churn_metrics["models"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    x = np.arange(len(df))
    w = 0.25
    axes[0].bar(x - w, df["roc_auc"], width=w, label="ROC-AUC")
    axes[0].bar(x, df["f1"], width=w, label="F1")
    axes[0].bar(x + w, df["recall"], width=w, label="Recall")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=28, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Comparaison des performances (jeu de test)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].barh(df["model"], df["train_time_s"], color="#457b9d")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Temps d'entraînement (s, CV incluse)")
    axes[1].set_title("Coût de calcul par modèle")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_feature_importances(fi_df: pd.DataFrame, best_model_name: str, out_path: Path) -> None:
    """Horizontal bar chart of top 15 feature importances for the best model."""
    sub = fi_df[fi_df["model"] == best_model_name].copy()
    if sub.empty:
        sub = fi_df[fi_df["model"] == "GBTClassifier"].copy()
    if sub.empty:
        return

    sub["abs_imp"] = sub["importance"].abs()
    top = sub.sort_values("abs_imp", ascending=False).head(15).iloc[::-1]

    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in top["importance"]]
    fig, ax = plt.subplots(figsize=(8.2, 5.5))
    ax.barh(top["feature"], top["importance"], color=colors)
    ax.set_title(f"Top 15 variables importantes — {top['model'].iloc[0]}")
    ax.set_xlabel("Importance / Coefficient standardisé")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_segment_churn_analysis(seg_df: pd.DataFrame, out_path: Path) -> None:
    """Cross-analysis: actual churn rate vs expected revenue at risk by KMeans segment."""
    labels = [
        f"Cluster {int(c)}\n(n={int(n)})"
        for c, n in zip(seg_df["kmeans_cluster"], seg_df["n_customers"])
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, seg_df["actual_churn_rate"] * 100, width=w, label="Churn réel (%)")
    axes[0].bar(x + w / 2, seg_df["avg_pred_churn_prob"] * 100, width=w, label="Prob. prédite (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Taux (%)")
    axes[0].set_title("Churn réel vs prédit par segment KMeans")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(labels, seg_df["expected_revenue_at_risk"] / 1000.0, color="#e76f51")
    axes[1].set_ylabel("Chiffre d'affaires à risque (k£)")
    axes[1].set_title("CA attendu à risque : Σ P(churn) × Montant")
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_threshold_and_calibration(thr_cal: dict, out_path: Path) -> None:
    """Plot F1/Precision/Recall vs threshold and reliability calibration curve."""
    sweep = pd.DataFrame(thr_cal["sweep"])
    cal = pd.DataFrame(thr_cal["calibration_bins"])
    prior_t = thr_cal["prior_adjusted_threshold"]["threshold"]
    best_t = thr_cal["best_f1_threshold"]["threshold"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axes[0].plot(sweep["threshold"], sweep["f1"], linewidth=2.2, label="F1")
    axes[0].plot(sweep["threshold"], sweep["precision"], linestyle="--", label="Précision")
    axes[0].plot(sweep["threshold"], sweep["recall"], linestyle="--", label="Rappel")
    axes[0].plot(sweep["threshold"], sweep["accuracy"], linestyle=":", label="Accuracy")
    axes[0].axvline(0.50, color="gray", linestyle=":", linewidth=1.4, label="Seuil défaut (0.50)")
    axes[0].axvline(
        prior_t,
        color="#e76f51",
        linestyle="-.",
        linewidth=1.6,
        label=f"Seuil prior train ({prior_t:.2f})",
    )
    axes[0].axvline(
        best_t,
        color="#2a9d8f",
        linestyle="-.",
        linewidth=1.4,
        label=f"Max F1 ({best_t:.2f})",
    )
    axes[0].set_title(f"Sensibilité au seuil — {thr_cal['model']}")
    axes[0].set_xlabel("Seuil de probabilité P(churn)")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=7.5, loc="lower left")
    axes[0].grid(alpha=0.25)

    axes[1].plot([0, 1], [0, 1], linestyle=":", color="gray", label="Calibration parfaite")
    axes[1].plot(
        cal["mean_pred_prob"],
        cal["actual_churn_rate"],
        marker="o",
        linewidth=2,
        color="#264653",
        label=f"{thr_cal['model']} (Brier={thr_cal['brier_score']:.3f})",
    )
    axes[1].fill_between(
        cal["mean_pred_prob"],
        cal["actual_churn_rate"],
        cal["mean_pred_prob"],
        alpha=0.12,
        color="#e76f51",
        label="Décalage saisonnier T4",
    )
    axes[1].set_title("Courbe de calibration (test T4 vs train hors T4)")
    axes[1].set_xlabel("Probabilité prédite moyenne")
    axes[1].set_ylabel("Taux de churn réel")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


@app.command()
def main(
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    predictions_path: Path = PROCESSED_DATA_DIR / "test_predictions.parquet",
):
    figures_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Génération des figures d'évaluation...")

    clustering_metrics = json.loads((reports_dir / "clustering_metrics.json").read_text())
    churn_metrics = json.loads((reports_dir / "churn_metrics.json").read_text())
    roc_data = json.loads((reports_dir / "roc_curves.json").read_text())
    fi_df = pd.read_csv(reports_dir / "feature_importances.csv")
    seg_df = pd.read_csv(reports_dir / "segment_error_analysis.csv")

    plot_clustering_selection(clustering_metrics, figures_dir / "clustering_selection.png")
    plot_roc_curves(roc_data, churn_metrics, figures_dir / "roc_curves.png")
    plot_model_comparison(churn_metrics, figures_dir / "model_comparison.png")
    plot_feature_importances(
        fi_df,
        churn_metrics["best_model"]["best_model_name"],
        figures_dir / "feature_importances.png",
    )
    plot_segment_churn_analysis(seg_df, figures_dir / "segment_churn_analysis.png")

    thr_path = reports_dir / "threshold_analysis.json"
    if thr_path.exists():
        thr_cal = json.loads(thr_path.read_text())
        plot_threshold_and_calibration(thr_cal, figures_dir / "threshold_calibration.png")

    logger.success(f"Figures générées dans {figures_dir}")


if __name__ == "__main__":
    app()
