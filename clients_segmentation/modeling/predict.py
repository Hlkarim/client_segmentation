import json
from pathlib import Path

from loguru import logger
from pyspark.ml import PipelineModel
from pyspark.ml.clustering import GaussianMixtureModel, KMeansModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
import typer

from clients_segmentation.config import MODELS_DIR, PROCESSED_DATA_DIR
from clients_segmentation.features import CLUSTERING_COLS
from clients_segmentation.spark_session import get_spark

app = typer.Typer()


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "customer_features.parquet",
    models_dir: Path = MODELS_DIR,
    predictions_path: Path = PROCESSED_DATA_DIR / "predictions.parquet",
    split: str = "test",
):
    """Run end-to-end inference: segmentation (KMeans + GMM) then churn prediction."""
    spark = get_spark("predict_mixed_pipeline")
    spark.sparkContext.setLogLevel("WARN")

    meta_path = models_dir / "best_model_meta.json"
    meta = json.loads(meta_path.read_text())
    logger.info(
        f"Inférence avec le meilleur modèle: {meta['best_model_name']} "
        f"(ROC-AUC test={meta['best_roc_auc']})"
    )

    df = spark.read.parquet(str(features_path))
    if split in {"train", "test"}:
        df = df.filter(F.col("split") == split)

    # Apply log1p + saved scaling pipeline for clustering
    log_cols = []
    for col_name in CLUSTERING_COLS:
        log_col = f"log_{col_name}"
        df = df.withColumn(log_col, F.log1p(F.greatest(F.col(col_name), F.lit(0.0))))
        log_cols.append(log_col)

    prep_model = PipelineModel.load(str(models_dir / "clustering_prep"))
    km_model = KMeansModel.load(str(models_dir / "kmeans_best"))
    gmm_model = GaussianMixtureModel.load(str(models_dir / "gmm_best"))
    churn_model = PipelineModel.load(str(models_dir / "churn_best_pipeline"))

    df = prep_model.transform(df)
    df = (
        km_model.transform(df)
        .withColumn("kmeans_cluster", F.col("prediction").cast("double"))
        .drop("prediction")
    )
    df = (
        gmm_model.transform(df)
        .withColumn("gmm_cluster", F.col("prediction").cast("double"))
        .withColumn("gmm_probs_arr", vector_to_array("probability"))
        .drop("prediction", "probability", "cluster_raw_vec", "cluster_scaled_vec", *log_cols)
    )

    gmm_prob_cols = [c for c in meta["cluster_feature_cols"] if c.startswith("gmm_prob_")]
    for i, col_name in enumerate(gmm_prob_cols):
        df = df.withColumn(col_name, F.col("gmm_probs_arr")[i])
    df = df.drop("gmm_probs_arr")

    # Predict churn probability and revenue at risk
    preds = (
        churn_model.transform(df)
        .withColumn("churn_prob", vector_to_array("probability")[1])
        .withColumn("revenue_at_risk", F.col("churn_prob") * F.col("monetary"))
    )

    out_cols = [
        "customer_id",
        "cutoff_date",
        "recency_days",
        "frequency",
        "monetary",
        "cancellation_rate",
        "kmeans_cluster",
        "gmm_cluster",
        *gmm_prob_cols,
        "churn_prob",
        "prediction",
        "revenue_at_risk",
    ]
    if "churn" in preds.columns:
        out_cols.insert(-3, "churn")

    preds = preds.select(*out_cols).cache()
    preds.write.mode("overwrite").parquet(str(predictions_path))
    logger.success(f"Prédictions écrites dans {predictions_path} ({preds.count():,} lignes)")
    preds.unpersist()

    spark.stop()


if __name__ == "__main__":
    app()
