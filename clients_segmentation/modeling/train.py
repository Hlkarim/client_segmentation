import csv
import json
from pathlib import Path
import time

from loguru import logger
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.clustering import GaussianMixture, KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (
    OneHotEncoder,
    StandardScaler,
    VectorAssembler,
)
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
import typer

from clients_segmentation.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from clients_segmentation.features import CLUSTERING_COLS, FEATURE_COLS
from clients_segmentation.spark_session import get_spark

app = typer.Typer()

K_CANDIDATES = [3, 4, 5, 6]
STABILITY_SEEDS = [42, 7, 123]


def _add_log_clustering_cols(df: DataFrame) -> tuple[DataFrame, list[str]]:
    log_cols = []
    for col_name in CLUSTERING_COLS:
        log_col = f"log_{col_name}"
        df = df.withColumn(log_col, F.log1p(F.greatest(F.col(col_name), F.lit(0.0))))
        log_cols.append(log_col)
    return df, log_cols


def _assign_rfm_baseline(train_df: DataFrame, test_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Rule-based RFM quartile segmentation baseline fit strictly on train quantiles."""
    r_q, f_q, m_q = train_df.approxQuantile(
        ["recency_days", "frequency", "monetary"], [0.25, 0.5, 0.75], 0.01
    )

    def _apply(df: DataFrame) -> DataFrame:
        r_score = (
            F.when(F.col("recency_days") <= r_q[0], 4)
            .when(F.col("recency_days") <= r_q[1], 3)
            .when(F.col("recency_days") <= r_q[2], 2)
            .otherwise(1)
        )
        f_score = (
            F.when(F.col("frequency") >= f_q[2], 4)
            .when(F.col("frequency") >= f_q[1], 3)
            .when(F.col("frequency") >= f_q[0], 2)
            .otherwise(1)
        )
        m_score = (
            F.when(F.col("monetary") >= m_q[2], 4)
            .when(F.col("monetary") >= m_q[1], 3)
            .when(F.col("monetary") >= m_q[0], 2)
            .otherwise(1)
        )
        total = r_score + f_score + m_score
        seg_id = F.when(total >= 10, 0).when(total >= 7, 1).when(total >= 5, 2).otherwise(3)
        seg_label = (
            F.when(total >= 10, "Champions")
            .when(total >= 7, "Loyal")
            .when(total >= 5, "At-Risk")
            .otherwise("Dormant")
        )
        return (
            df.withColumn("rfm_score", total)
            .withColumn("rfm_cluster", seg_id.cast("double"))
            .withColumn("rfm_segment", seg_label)
        )

    return _apply(train_df), _apply(test_df)


def run_segmentation(
    train_df: DataFrame, test_df: DataFrame, models_dir: Path
) -> tuple[DataFrame, DataFrame, dict, list[str]]:
    """Stage 1: Fit RFM baseline, KMeans, and GaussianMixture strictly on train snapshots."""
    logger.info("=== Stage 1: Segmentation client (RFM baseline, KMeans, GaussianMixture) ===")
    train_log, log_cols = _add_log_clustering_cols(train_df)
    test_log, _ = _add_log_clustering_cols(test_df)

    # Fit shared preprocessing scaler on train only
    prep_pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=log_cols, outputCol="cluster_raw_vec"),
            StandardScaler(
                inputCol="cluster_raw_vec",
                outputCol="cluster_scaled_vec",
                withMean=True,
                withStd=True,
            ),
        ]
    )
    prep_model = prep_pipeline.fit(train_log)
    train_vec = prep_model.transform(train_log).cache()
    test_vec = prep_model.transform(test_log).cache()

    silhouette_eval = ClusteringEvaluator(
        featuresCol="cluster_scaled_vec",
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    clustering_results = {
        "rfm_baseline": {},
        "kmeans": [],
        "kmeans_stability": {},
        "gaussian_mixture": [],
    }

    # 1. Baseline RFM quantile rules
    t0 = time.perf_counter()
    train_rfm, test_rfm = _assign_rfm_baseline(train_vec, test_vec)
    rfm_time = time.perf_counter() - t0
    rfm_sil_train = float(
        silhouette_eval.evaluate(
            train_rfm.withColumn("prediction", F.col("rfm_cluster").cast("int"))
        )
    )
    rfm_sil_test = float(
        silhouette_eval.evaluate(
            test_rfm.withColumn("prediction", F.col("rfm_cluster").cast("int"))
        )
    )
    clustering_results["rfm_baseline"] = {
        "k": 4,
        "silhouette_train": rfm_sil_train,
        "silhouette_test": rfm_sil_test,
        "train_time_s": round(rfm_time, 3),
    }
    logger.info(f"RFM baseline (k=4): sil_train={rfm_sil_train:.4f}, sil_test={rfm_sil_test:.4f}")

    # 2. KMeans sweep over k
    best_km = None
    best_km_sil = -1.0
    best_km_k = None
    for k in K_CANDIDATES:
        t0 = time.perf_counter()
        km = KMeans(
            featuresCol="cluster_scaled_vec",
            predictionCol="prediction",
            k=k,
            seed=42,
            maxIter=50,
        )
        km_model = km.fit(train_vec)
        elapsed = time.perf_counter() - t0

        train_pred = km_model.transform(train_vec)
        test_pred = km_model.transform(test_vec)
        sil_train = float(silhouette_eval.evaluate(train_pred))
        sil_test = float(silhouette_eval.evaluate(test_pred))
        inertia = float(km_model.summary.trainingCost)

        entry = {
            "k": k,
            "silhouette_train": round(sil_train, 4),
            "silhouette_test": round(sil_test, 4),
            "inertia": round(inertia, 2),
            "train_time_s": round(elapsed, 3),
        }
        clustering_results["kmeans"].append(entry)
        logger.info(
            f"KMeans k={k}: sil_train={sil_train:.4f}, sil_test={sil_test:.4f}, "
            f"inertia={inertia:,.1f}, time={elapsed:.2f}s"
        )
        if sil_train > best_km_sil:
            best_km_sil = sil_train
            best_km = km_model
            best_km_k = k

    # Multi-seed stability check for best KMeans k
    seed_sils = []
    for seed in STABILITY_SEEDS:
        km_s = KMeans(featuresCol="cluster_scaled_vec", k=best_km_k, seed=seed, maxIter=50).fit(
            train_vec
        )
        seed_sils.append(float(silhouette_eval.evaluate(km_s.transform(train_vec))))
    clustering_results["kmeans_stability"] = {
        "best_k": best_km_k,
        "seeds": STABILITY_SEEDS,
        "silhouettes": [round(s, 4) for s in seed_sils],
        "mean": round(float(np.mean(seed_sils)), 4),
        "std": round(float(np.std(seed_sils)), 4),
    }

    # 3. GaussianMixture sweep over k (soft probabilistic clustering)
    best_gmm = None
    best_gmm_sil = -1.0
    best_gmm_k = None
    for k in K_CANDIDATES:
        t0 = time.perf_counter()
        gmm = GaussianMixture(
            featuresCol="cluster_scaled_vec",
            predictionCol="prediction",
            probabilityCol="probability",
            k=k,
            seed=42,
            maxIter=50,
        )
        gmm_model = gmm.fit(train_vec)
        elapsed = time.perf_counter() - t0

        train_pred = gmm_model.transform(train_vec)
        test_pred = gmm_model.transform(test_vec)
        sil_train = float(silhouette_eval.evaluate(train_pred))
        sil_test = float(silhouette_eval.evaluate(test_pred))
        log_lik = float(gmm_model.summary.logLikelihood)

        entry = {
            "k": k,
            "silhouette_train": round(sil_train, 4),
            "silhouette_test": round(sil_test, 4),
            "log_likelihood": round(log_lik, 2),
            "train_time_s": round(elapsed, 3),
        }
        clustering_results["gaussian_mixture"].append(entry)
        logger.info(
            f"GMM    k={k}: sil_train={sil_train:.4f}, sil_test={sil_test:.4f}, "
            f"logLik={log_lik:,.1f}, time={elapsed:.2f}s"
        )
        if sil_train > best_gmm_sil:
            best_gmm_sil = sil_train
            best_gmm = gmm_model
            best_gmm_k = k

    clustering_results["best_kmeans_k"] = best_km_k
    clustering_results["best_gmm_k"] = best_gmm_k

    # Save clustering models (prep scaler + best KMeans + best GMM)
    prep_model.write().overwrite().save(str(models_dir / "clustering_prep"))
    best_km.write().overwrite().save(str(models_dir / "kmeans_best"))
    best_gmm.write().overwrite().save(str(models_dir / "gmm_best"))

    # Attach RFM, KMeans hard cluster, and GMM hard cluster + soft probabilities
    gmm_prob_cols = [f"gmm_prob_{i}" for i in range(best_gmm_k)]

    def _enrich(df_rfm: DataFrame) -> DataFrame:
        out = (
            best_km.transform(df_rfm)
            .withColumn("kmeans_cluster", F.col("prediction").cast("double"))
            .drop("prediction")
        )
        out = (
            best_gmm.transform(out)
            .withColumn("gmm_cluster", F.col("prediction").cast("double"))
            .withColumn("gmm_probs_arr", vector_to_array("probability"))
            .drop("prediction", "probability", "cluster_raw_vec", "cluster_scaled_vec")
        )
        for i, col_name in enumerate(gmm_prob_cols):
            out = out.withColumn(col_name, F.col("gmm_probs_arr")[i])
        out = out.drop("gmm_probs_arr", *log_cols)
        return out

    train_enriched = _enrich(train_rfm).cache()
    test_enriched = _enrich(test_rfm).cache()

    train_vec.unpersist()
    test_vec.unpersist()

    cluster_feature_cols = ["kmeans_cluster", *gmm_prob_cols]
    return train_enriched, test_enriched, clustering_results, cluster_feature_cols


def _compute_roc_curve(y_true: np.ndarray, y_score: np.ndarray, n_points: int = 101) -> dict:
    """Pure numpy ROC curve computation (no scikit-learn)."""
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    n_pos = max(float(np.sum(y_true == 1)), 1.0)
    n_neg = max(float(np.sum(y_true == 0)), 1.0)

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])

    idx = np.linspace(0, len(fpr) - 1, min(n_points, len(fpr))).astype(int)
    return {
        "fpr": [round(float(x), 5) for x in fpr[idx]],
        "tpr": [round(float(x), 5) for x in tpr[idx]],
    }


def _compute_threshold_and_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    train_churn_rate: float,
    n_bins: int = 10,
) -> dict:
    """Compute threshold sweep, prior-adjusted threshold metrics, and calibration bins."""

    def _metrics_at(thr: float) -> dict:
        pred = (y_prob >= thr).astype(int)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        tn = int(np.sum((y_true == 0) & (pred == 0)))
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        acc = (tp + tn) / max(len(y_true), 1)
        return {
            "threshold": round(float(thr), 4),
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "accuracy": round(float(acc), 4),
            "pred_pos_rate": round(float(np.mean(pred)), 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    sweep = [_metrics_at(t) for t in np.arange(0.10, 0.91, 0.02)]
    default_m = _metrics_at(0.50)
    prior_m = _metrics_at(train_churn_rate)
    best_f1_m = max(sweep, key=lambda d: d["f1"])

    # Calibration curve (10 equal-width bins over [0, 1])
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    cal_bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            cal_bins.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": cnt,
                    "mean_pred_prob": round(float(np.mean(y_prob[mask])), 4),
                    "actual_churn_rate": round(float(np.mean(y_true[mask])), 4),
                }
            )

    brier = float(np.mean((y_prob - y_true) ** 2))
    return {
        "train_churn_rate": round(float(train_churn_rate), 4),
        "test_churn_rate": round(float(np.mean(y_true)), 4),
        "brier_score": round(brier, 4),
        "default_threshold": default_m,
        "prior_adjusted_threshold": prior_m,
        "best_f1_threshold": best_f1_m,
        "sweep": sweep,
        "calibration_bins": cal_bins,
    }


def _evaluate_predictions(
    pred_df: DataFrame,
    model_name: str,
    train_time_s: float,
    best_params: dict,
    roc_curves: dict,
    prob_col: str = "churn_prob",
    pred_col: str = "prediction",
) -> dict:
    """Evaluate binary churn predictions using Spark MLlib evaluators."""
    pred_df = pred_df.cache()
    auc_eval = BinaryClassificationEvaluator(
        labelCol="churn", rawPredictionCol=prob_col, metricName="areaUnderROC"
    )
    pr_eval = BinaryClassificationEvaluator(
        labelCol="churn", rawPredictionCol=prob_col, metricName="areaUnderPR"
    )
    acc_eval = MulticlassClassificationEvaluator(
        labelCol="churn", predictionCol=pred_col, metricName="accuracy"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="churn", predictionCol=pred_col, metricName="f1"
    )
    prec_eval = MulticlassClassificationEvaluator(
        labelCol="churn", predictionCol=pred_col, metricName="precisionByLabel", metricLabel=1.0
    )
    rec_eval = MulticlassClassificationEvaluator(
        labelCol="churn", predictionCol=pred_col, metricName="recallByLabel", metricLabel=1.0
    )

    auc = float(auc_eval.evaluate(pred_df))
    pr_auc = float(pr_eval.evaluate(pred_df))
    acc = float(acc_eval.evaluate(pred_df))
    f1 = float(f1_eval.evaluate(pred_df))
    precision = float(prec_eval.evaluate(pred_df))
    recall = float(rec_eval.evaluate(pred_df))

    # Confusion matrix counts
    cm = pred_df.select(
        F.sum(F.when((F.col("churn") == 1) & (F.col(pred_col) == 1), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("churn") == 0) & (F.col(pred_col) == 1), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("churn") == 0) & (F.col(pred_col) == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("churn") == 1) & (F.col(pred_col) == 0), 1).otherwise(0)).alias("fn"),
    ).first()

    # Collect compact arrays for ROC curve (only ~4.5k test rows)
    rows = pred_df.select("churn", prob_col).collect()
    pred_df.unpersist()
    y_true = np.array([r[0] for r in rows], dtype=float)
    y_score = np.array([r[1] for r in rows], dtype=float)
    roc_curves[model_name] = _compute_roc_curve(y_true, y_score)

    logger.info(
        f"[{model_name}] AUC={auc:.4f} | PR-AUC={pr_auc:.4f} | F1={f1:.4f} | "
        f"Recall={recall:.4f} | Prec={precision:.4f} | Acc={acc:.4f} | Time={train_time_s:.2f}s"
    )
    return {
        "model": model_name,
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "accuracy": round(acc, 4),
        "train_time_s": round(train_time_s, 3),
        "tp": int(cm["tp"] or 0),
        "fp": int(cm["fp"] or 0),
        "tn": int(cm["tn"] or 0),
        "fn": int(cm["fn"] or 0),
        "best_params": best_params,
    }


def _extract_feature_importances(
    model_name: str,
    pipeline_model,
    feature_names: list[str],
) -> list[dict]:
    last_stage = pipeline_model.stages[-1]
    rows = []
    if hasattr(last_stage, "featureImportances"):
        vals = last_stage.featureImportances.toArray()
        for name, val in zip(feature_names, vals):
            rows.append({"model": model_name, "feature": name, "importance": round(float(val), 6)})
    elif hasattr(last_stage, "coefficients"):
        vals = last_stage.coefficients.toArray()
        for name, val in zip(feature_names, vals):
            rows.append({"model": model_name, "feature": name, "importance": round(float(val), 6)})
    return sorted(rows, key=lambda r: abs(r["importance"]), reverse=True)


def run_churn_modeling(
    train_df: DataFrame,
    test_df: DataFrame,
    cluster_feature_cols: list[str],
    models_dir: Path,
    reports_dir: Path,
    predictions_path: Path,
) -> tuple[list[dict], dict]:
    """Stage 2: Train and compare churn baselines, LR, RF, GBT, and cluster-feature ablation."""
    logger.info("=== Stage 2: Prédiction de churn (baselines, LR, RF, GBT, ablation) ===")
    metrics_list = []
    roc_curves = {}
    importance_rows = []
    fitted_models = {}

    cv_evaluator = BinaryClassificationEvaluator(
        labelCol="churn", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )

    # Baseline 1: Majority class
    train_churn_rate = float(train_df.agg(F.avg("churn")).first()[0])
    majority_label = 1.0 if train_churn_rate >= 0.5 else 0.0
    t0 = time.perf_counter()
    maj_pred = test_df.withColumn("churn_prob", F.lit(train_churn_rate)).withColumn(
        "prediction", F.lit(majority_label)
    )
    metrics_list.append(
        _evaluate_predictions(
            maj_pred,
            "Baseline_Majority",
            time.perf_counter() - t0,
            {"majority_label": majority_label, "train_churn_rate": round(train_churn_rate, 4)},
            roc_curves,
        )
    )

    # Baseline 2: Recency heuristic (> 90 days since last order -> churn)
    max_rec = float(train_df.agg(F.max("recency_days")).first()[0])
    t0 = time.perf_counter()
    rec_pred = test_df.withColumn(
        "churn_prob", F.least(F.col("recency_days") / F.lit(max_rec), F.lit(1.0))
    ).withColumn("prediction", F.when(F.col("recency_days") > 90.0, 1.0).otherwise(0.0))
    metrics_list.append(
        _evaluate_predictions(
            rec_pred,
            "Baseline_Recency90d",
            time.perf_counter() - t0,
            {"threshold_days": 90},
            roc_curves,
        )
    )

    def _fit_cv_model(
        name: str,
        feature_cols: list[str],
        estimator,
        param_grid_fn,
        scale: bool = False,
        include_ohe_cluster: bool = False,
    ) -> tuple[dict, DataFrame, object, list[str]]:
        stages = []
        assembler_inputs = list(feature_cols)
        expanded_names = list(feature_cols)

        if include_ohe_cluster and "kmeans_cluster" in assembler_inputs:
            assembler_inputs.remove("kmeans_cluster")
            expanded_names.remove("kmeans_cluster")
            ohe = OneHotEncoder(
                inputCols=["kmeans_cluster"],
                outputCols=["kmeans_ohe"],
                handleInvalid="keep",
            )
            stages.append(ohe)
            assembler_inputs.append("kmeans_ohe")
            k_count = int(train_df.select("kmeans_cluster").distinct().count())
            expanded_names.extend([f"kmeans_ohe_{i}" for i in range(k_count)])

        stages.append(VectorAssembler(inputCols=assembler_inputs, outputCol="raw_features"))
        last_input = "raw_features"
        if scale:
            stages.append(
                StandardScaler(
                    inputCol="raw_features",
                    outputCol="features",
                    withMean=True,
                    withStd=True,
                )
            )
            last_input = "features"
        estimator = estimator.setFeaturesCol(last_input)
        stages.append(estimator)

        pipeline = Pipeline(stages=stages)
        grid = param_grid_fn(estimator)
        cv = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=grid,
            evaluator=cv_evaluator,
            numFolds=3,
            seed=42,
            parallelism=1,
        )

        t0 = time.perf_counter()
        cv_model = cv.fit(train_df)
        elapsed = time.perf_counter() - t0

        best_model = cv_model.bestModel
        best_stage = best_model.stages[-1]
        best_params = {
            p.name: v
            for p, v in best_stage.extractParamMap().items()
            if p.name
            in {"regParam", "elasticNetParam", "numTrees", "maxDepth", "maxIter", "stepSize"}
        }

        pred_df = best_model.transform(test_df).withColumn(
            "churn_prob", vector_to_array("probability")[1]
        )
        m = _evaluate_predictions(pred_df, name, elapsed, best_params, roc_curves)
        fitted_models[name] = best_model
        return m, pred_df, best_model, expanded_names

    # 3. Logistic Regression (base features)
    m_lr, _, best_lr, names_lr = _fit_cv_model(
        "LogisticRegression",
        FEATURE_COLS,
        LogisticRegression(labelCol="churn", maxIter=100),
        lambda e: (
            ParamGridBuilder()
            .addGrid(e.regParam, [0.01, 0.1, 0.5])
            .addGrid(e.elasticNetParam, [0.0, 0.5])
            .build()
        ),
        scale=True,
    )
    metrics_list.append(m_lr)
    importance_rows.extend(_extract_feature_importances("LogisticRegression", best_lr, names_lr))

    # 4. Random Forest Classifier (base features)
    m_rf, _, best_rf, names_rf = _fit_cv_model(
        "RandomForest",
        FEATURE_COLS,
        RandomForestClassifier(labelCol="churn", seed=42),
        lambda e: (
            ParamGridBuilder().addGrid(e.numTrees, [50, 100]).addGrid(e.maxDepth, [5, 8]).build()
        ),
        scale=False,
    )
    metrics_list.append(m_rf)
    importance_rows.extend(_extract_feature_importances("RandomForest", best_rf, names_rf))

    # 5. Gradient Boosted Trees (base features)
    m_gbt, _, best_gbt, names_gbt = _fit_cv_model(
        "GBTClassifier",
        FEATURE_COLS,
        GBTClassifier(labelCol="churn", seed=42),
        lambda e: (
            ParamGridBuilder()
            .addGrid(e.maxIter, [30, 50])
            .addGrid(e.maxDepth, [3, 5])
            .addGrid(e.stepSize, [0.1])
            .build()
        ),
        scale=False,
    )
    metrics_list.append(m_gbt)
    importance_rows.extend(_extract_feature_importances("GBTClassifier", best_gbt, names_gbt))

    # 6. Ablation: enriched features (+ KMeans OHE + GMM soft probabilities)
    enriched_cols = [*FEATURE_COLS, *cluster_feature_cols]
    m_lr_cl, _, best_lr_cl, names_lr_cl = _fit_cv_model(
        "LogisticRegression+Clusters",
        enriched_cols,
        LogisticRegression(labelCol="churn", maxIter=100),
        lambda e: (
            ParamGridBuilder()
            .addGrid(e.regParam, [0.01, 0.1, 0.5])
            .addGrid(e.elasticNetParam, [0.0, 0.5])
            .build()
        ),
        scale=True,
        include_ohe_cluster=True,
    )
    metrics_list.append(m_lr_cl)
    importance_rows.extend(
        _extract_feature_importances("LogisticRegression+Clusters", best_lr_cl, names_lr_cl)
    )

    m_gbt_cl, _, best_gbt_cl, names_gbt_cl = _fit_cv_model(
        "GBTClassifier+Clusters",
        enriched_cols,
        GBTClassifier(labelCol="churn", seed=42),
        lambda e: (
            ParamGridBuilder()
            .addGrid(e.maxIter, [30, 50])
            .addGrid(e.maxDepth, [3, 5])
            .addGrid(e.stepSize, [0.1])
            .build()
        ),
        scale=False,
        include_ohe_cluster=True,
    )
    metrics_list.append(m_gbt_cl)
    importance_rows.extend(
        _extract_feature_importances("GBTClassifier+Clusters", best_gbt_cl, names_gbt_cl)
    )

    # Select best overall model by ROC-AUC
    ml_candidates = [m for m in metrics_list if m["model"] in fitted_models]
    best_entry = max(ml_candidates, key=lambda m: (m["roc_auc"], m["f1"]))
    best_name = best_entry["model"]
    best_pipeline = fitted_models[best_name]
    logger.success(
        f"Meilleur modèle retenu: {best_name} "
        f"(ROC-AUC={best_entry['roc_auc']:.4f}, F1={best_entry['f1']:.4f})"
    )

    # Save best model pipeline and test predictions
    best_pipeline.write().overwrite().save(str(models_dir / "churn_best_pipeline"))

    best_pred_df = (
        best_pipeline.transform(test_df)
        .withColumn("churn_prob", vector_to_array("probability")[1])
        .withColumn("revenue_at_risk", F.col("churn_prob") * F.col("monetary"))
        .cache()
    )

    keep_cols = [
        "customer_id",
        "cutoff_date",
        "recency_days",
        "frequency",
        "monetary",
        "cancellation_rate",
        "rfm_segment",
        "kmeans_cluster",
        "gmm_cluster",
        *[c for c in cluster_feature_cols if c.startswith("gmm_prob_")],
        "churn",
        "churn_prob",
        "prediction",
        "revenue_at_risk",
    ]
    best_pred_df.select(*keep_cols).write.mode("overwrite").parquet(str(predictions_path))

    # Threshold & calibration analysis for the best model (diagnoses Q4 seasonal shift)
    best_rows = best_pred_df.select("churn", "churn_prob").collect()
    y_true_best = np.array([r[0] for r in best_rows], dtype=float)
    y_prob_best = np.array([r[1] for r in best_rows], dtype=float)
    thr_cal = _compute_threshold_and_calibration(y_true_best, y_prob_best, train_churn_rate)
    thr_cal["model"] = best_name
    (reports_dir / "threshold_analysis.json").write_text(json.dumps(thr_cal, indent=2))
    logger.info(
        f"[{best_name}] Seuil 0.50 -> F1={thr_cal['default_threshold']['f1']:.4f}, "
        f"Acc={thr_cal['default_threshold']['accuracy']:.4f} | "
        f"Seuil ajusté prior ({thr_cal['prior_adjusted_threshold']['threshold']:.3f}) -> "
        f"F1={thr_cal['prior_adjusted_threshold']['f1']:.4f}, "
        f"Acc={thr_cal['prior_adjusted_threshold']['accuracy']:.4f}, "
        f"Prec={thr_cal['prior_adjusted_threshold']['precision']:.4f}, "
        f"Rec={thr_cal['prior_adjusted_threshold']['recall']:.4f}"
    )

    # Write feature importances CSV
    fi_path = reports_dir / "feature_importances.csv"
    with fi_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "feature", "importance"])
        writer.writeheader()
        writer.writerows(importance_rows)

    # Segment-level error & revenue-at-risk analysis on test set
    seg_analysis = (
        best_pred_df.groupBy("kmeans_cluster")
        .agg(
            F.count("*").alias("n_customers"),
            F.avg("recency_days").alias("avg_recency_days"),
            F.avg("frequency").alias("avg_frequency"),
            F.avg("monetary").alias("avg_monetary"),
            F.avg("cancellation_rate").alias("avg_cancellation_rate"),
            F.sum("monetary").alias("total_revenue"),
            F.avg("churn").alias("actual_churn_rate"),
            F.avg("churn_prob").alias("avg_pred_churn_prob"),
            F.sum("revenue_at_risk").alias("expected_revenue_at_risk"),
            F.sum(
                F.when((F.col("churn") == 1) & (F.col("prediction") == 1), 1).otherwise(0)
            ).alias("tp"),
            F.sum(
                F.when((F.col("churn") == 0) & (F.col("prediction") == 1), 1).otherwise(0)
            ).alias("fp"),
            F.sum(
                F.when((F.col("churn") == 0) & (F.col("prediction") == 0), 1).otherwise(0)
            ).alias("tn"),
            F.sum(
                F.when((F.col("churn") == 1) & (F.col("prediction") == 0), 1).otherwise(0)
            ).alias("fn"),
        )
        .orderBy("kmeans_cluster")
        .collect()
    )
    best_pred_df.unpersist()
    seg_rows = [
        {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.asDict().items()}
        for r in seg_analysis
    ]
    seg_path = reports_dir / "segment_error_analysis.csv"
    if seg_rows:
        with seg_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(seg_rows[0].keys()))
            writer.writeheader()
            writer.writerows(seg_rows)

    # Save model comparison CSV
    comp_path = reports_dir / "model_comparison.csv"
    csv_fields = [
        "model",
        "roc_auc",
        "pr_auc",
        "f1",
        "recall",
        "precision",
        "accuracy",
        "train_time_s",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    with comp_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in metrics_list:
            writer.writerow({k: row[k] for k in csv_fields})

    # Save metadata JSON for predict.py and reporting
    best_meta = {
        "best_model_name": best_name,
        "best_roc_auc": best_entry["roc_auc"],
        "uses_cluster_features": "+Clusters" in best_name,
        "cluster_feature_cols": cluster_feature_cols,
    }
    (models_dir / "best_model_meta.json").write_text(json.dumps(best_meta, indent=2))
    (reports_dir / "roc_curves.json").write_text(json.dumps(roc_curves, indent=2))
    (reports_dir / "churn_metrics.json").write_text(
        json.dumps({"best_model": best_meta, "models": metrics_list}, indent=2)
    )

    return metrics_list, best_meta


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "customer_features.parquet",
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    predictions_path: Path = PROCESSED_DATA_DIR / "test_predictions.parquet",
):
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    spark: SparkSession = get_spark("train_mixed_pipeline")
    spark.sparkContext.setLogLevel("WARN")

    logger.info(f"Chargement des variables depuis {features_path}")
    df = spark.read.parquet(str(features_path))
    train_df = df.filter(F.col("split") == "train").cache()
    test_df = df.filter(F.col("split") == "test").cache()
    logger.info(f"Train: {train_df.count():,} lignes | Test: {test_df.count():,} lignes")

    train_seg, test_seg, clustering_results, cluster_feature_cols = run_segmentation(
        train_df, test_df, models_dir
    )
    (reports_dir / "clustering_metrics.json").write_text(json.dumps(clustering_results, indent=2))

    run_churn_modeling(
        train_seg,
        test_seg,
        cluster_feature_cols,
        models_dir,
        reports_dir,
        predictions_path,
    )

    train_df.unpersist()
    test_df.unpersist()
    train_seg.unpersist()
    test_seg.unpersist()
    spark.stop()
    logger.success("Entraînement terminé (segmentation + prédiction de churn).")


if __name__ == "__main__":
    app()
