from datetime import date, timedelta
from pathlib import Path

from loguru import logger
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
import typer

from clients_segmentation.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from clients_segmentation.spark_session import get_spark

app = typer.Typer()

# Rolling temporal cutoffs with a fixed 365-day lookback window and 90-day prediction horizon.
# Every train cutoff's 90-day target window ends strictly before TEST_CUTOFF (zero label leakage).
LOOKBACK_DAYS = 365
HORIZON_DAYS = 90
TRAIN_CUTOFFS = ["2010-12-01", "2011-01-30", "2011-03-31", "2011-05-30"]
TEST_CUTOFF = "2011-09-10"

FEATURE_COLS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_basket_value",
    "tenure_days",
    "is_single_order",
    "orders_per_30d",
    "avg_days_between_orders",
    "std_days_between_orders",
    "overdue_ratio",
    "frequency_last_90d",
    "monetary_last_90d",
    "monetary_ratio_90d_vs_prior",
    "n_active_months",
    "n_unique_products",
    "total_quantity",
    "avg_items_per_order",
    "avg_unit_price",
    "weekend_order_ratio",
    "is_uk",
    "n_cancellations",
    "returned_amount",
    "cancellation_rate",
]

# Core behavioral columns suited for RFM+ segmentation (log1p + StandardScaler)
CLUSTERING_COLS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_basket_value",
    "n_unique_products",
    "cancellation_rate",
]


def build_snapshot_features(
    transactions: DataFrame,
    cancellations: DataFrame,
    cutoff_str: str,
    split: str,
    lookback_days: int = LOOKBACK_DAYS,
    horizon_days: int = HORIZON_DAYS,
    include_label: bool = True,
) -> DataFrame:
    """Build strictly leak-free customer features for a single cutoff date T.

    Features are aggregated from [T - lookback_days, T).
    When include_label=True, churn=1 if customer has 0 purchases in [T, T + horizon_days).
    """
    cutoff = date.fromisoformat(cutoff_str)
    start_str = (cutoff - timedelta(days=lookback_days)).isoformat()
    end_str = (cutoff + timedelta(days=horizon_days)).isoformat()
    recent_90_str = (cutoff - timedelta(days=90)).isoformat()
    prior_180_str = (cutoff - timedelta(days=180)).isoformat()

    cutoff_ts = F.to_timestamp(F.lit(cutoff_str))
    start_ts = F.to_timestamp(F.lit(start_str))
    end_ts = F.to_timestamp(F.lit(end_str))
    recent_90_ts = F.to_timestamp(F.lit(recent_90_str))
    prior_180_ts = F.to_timestamp(F.lit(prior_180_str))

    # Historical transactions strictly before cutoff
    hist = transactions.filter(
        (F.col("invoice_date") >= start_ts) & (F.col("invoice_date") < cutoff_ts)
    )

    # Order-level table for inter-purchase intervals and weekend ratio
    orders = hist.groupBy("customer_id", "invoice_no").agg(
        F.min("invoice_date").alias("order_date"),
        F.sum("total_price").alias("order_total"),
    )
    w_cust = Window.partitionBy("customer_id").orderBy("order_date", "invoice_no")
    orders = orders.withColumn("prev_order_date", F.lag("order_date").over(w_cust)).withColumn(
        "gap_days",
        F.datediff(F.col("order_date"), F.col("prev_order_date")).cast("double"),
    )

    order_stats = orders.groupBy("customer_id").agg(
        F.avg("gap_days").alias("avg_gap_raw"),
        F.stddev_samp("gap_days").alias("std_gap_raw"),
        F.avg(F.when(F.dayofweek("order_date").isin(1, 7), 1.0).otherwise(0.0)).alias(
            "weekend_order_ratio"
        ),
    )

    # Customer-level transaction aggregations
    base = hist.groupBy("customer_id").agg(
        F.datediff(cutoff_ts, F.max("invoice_date")).cast("double").alias("recency_days"),
        F.datediff(cutoff_ts, F.min("invoice_date")).cast("double").alias("tenure_days"),
        F.countDistinct("invoice_no").cast("double").alias("frequency"),
        F.sum("total_price").cast("double").alias("monetary"),
        F.countDistinct(F.date_format("invoice_date", "yyyy-MM"))
        .cast("double")
        .alias("n_active_months"),
        F.countDistinct("stock_code").cast("double").alias("n_unique_products"),
        F.sum("quantity").cast("double").alias("total_quantity"),
        F.avg("unit_price").cast("double").alias("avg_unit_price"),
        F.countDistinct(F.when(F.col("invoice_date") >= recent_90_ts, F.col("invoice_no")))
        .cast("double")
        .alias("frequency_last_90d"),
        F.sum(F.when(F.col("invoice_date") >= recent_90_ts, F.col("total_price")).otherwise(0.0))
        .cast("double")
        .alias("monetary_last_90d"),
        F.sum(
            F.when(
                (F.col("invoice_date") >= prior_180_ts) & (F.col("invoice_date") < recent_90_ts),
                F.col("total_price"),
            ).otherwise(0.0)
        )
        .cast("double")
        .alias("monetary_prev_90d"),
        F.max(F.when(F.col("country") == "United Kingdom", 1.0).otherwise(0.0)).alias("is_uk"),
    )

    # Historical cancellations strictly before cutoff
    hist_cancel = cancellations.filter(
        (F.col("invoice_date") >= start_ts) & (F.col("invoice_date") < cutoff_ts)
    )
    cancel_stats = hist_cancel.groupBy("customer_id").agg(
        F.countDistinct("invoice_no").cast("double").alias("n_cancellations"),
        F.sum("returned_amount").cast("double").alias("returned_amount"),
    )

    df = (
        base.join(order_stats, on="customer_id", how="left")
        .join(cancel_stats, on="customer_id", how="left")
        .fillna({"n_cancellations": 0.0, "returned_amount": 0.0, "weekend_order_ratio": 0.0})
    )

    df = (
        df.withColumn("avg_basket_value", F.col("monetary") / F.col("frequency"))
        .withColumn("is_single_order", F.when(F.col("frequency") <= 1.0, 1.0).otherwise(0.0))
        .withColumn(
            "orders_per_30d",
            F.col("frequency") / F.greatest(F.col("tenure_days"), F.lit(1.0)) * F.lit(30.0),
        )
        .withColumn(
            "avg_days_between_orders",
            F.coalesce(F.col("avg_gap_raw"), F.lit(float(lookback_days))),
        )
        .withColumn(
            "std_days_between_orders",
            F.coalesce(F.col("std_gap_raw"), F.lit(0.0)),
        )
        .withColumn(
            "overdue_ratio",
            F.col("recency_days") / F.greatest(F.col("avg_days_between_orders"), F.lit(1.0)),
        )
        .withColumn(
            "monetary_ratio_90d_vs_prior",
            F.col("monetary_last_90d") / (F.col("monetary_prev_90d") + F.lit(1.0)),
        )
        .withColumn("avg_items_per_order", F.col("total_quantity") / F.col("frequency"))
        .withColumn(
            "cancellation_rate",
            F.col("n_cancellations") / (F.col("frequency") + F.col("n_cancellations")),
        )
        .withColumn("cutoff_date", F.lit(cutoff_str))
        .withColumn("split", F.lit(split))
    )

    select_cols = ["customer_id", "cutoff_date", "split", *FEATURE_COLS]

    if include_label:
        future_buyers = (
            transactions.filter(
                (F.col("invoice_date") >= cutoff_ts) & (F.col("invoice_date") < end_ts)
            )
            .select("customer_id")
            .distinct()
            .withColumn("repurchased", F.lit(1))
        )
        df = df.join(future_buyers, on="customer_id", how="left").withColumn(
            "churn", F.when(F.col("repurchased").isNull(), 1.0).otherwise(0.0)
        )
        select_cols.append("churn")

    return df.select(*select_cols)


def build_rolling_dataset(
    transactions: DataFrame,
    cancellations: DataFrame,
    train_cutoffs: list[str] = TRAIN_CUTOFFS,
    test_cutoff: str = TEST_CUTOFF,
) -> DataFrame:
    """Build combined rolling train snapshots and held-out future test snapshot."""
    snapshots = []
    for cutoff in train_cutoffs:
        snap = build_snapshot_features(transactions, cancellations, cutoff, split="train").cache()
        n_rows, churn_rate = snap.agg(F.count("*"), F.avg("churn")).first()
        logger.info(
            f"Train snapshot {cutoff}: {n_rows:,} clients | taux de churn = {churn_rate:.1%}"
        )
        snapshots.append(snap)

    test_snap = build_snapshot_features(
        transactions, cancellations, test_cutoff, split="test"
    ).cache()
    n_test, test_churn_rate = test_snap.agg(F.count("*"), F.avg("churn")).first()
    logger.info(
        f"Test  snapshot {test_cutoff}: {n_test:,} clients | taux de churn = {test_churn_rate:.1%}"
    )
    snapshots.append(test_snap)

    result = snapshots[0]
    for snap in snapshots[1:]:
        result = result.unionByName(snap)
    return result


@app.command()
def main(
    transactions_path: Path = INTERIM_DATA_DIR / "transactions_clean.parquet",
    cancellations_path: Path = INTERIM_DATA_DIR / "cancellations_clean.parquet",
    output_path: Path = PROCESSED_DATA_DIR / "customer_features.parquet",
):
    spark = get_spark("features")
    spark.sparkContext.setLogLevel("WARN")

    logger.info(f"Lecture de {transactions_path} et {cancellations_path}")
    transactions = spark.read.parquet(str(transactions_path)).cache()
    cancellations = spark.read.parquet(str(cancellations_path)).cache()

    features_df = build_rolling_dataset(transactions, cancellations)
    features_df.write.mode("overwrite").parquet(str(output_path))
    logger.success(f"Variables sauvegardées dans {output_path}")

    transactions.unpersist()
    cancellations.unpersist()
    spark.stop()


if __name__ == "__main__":
    app()
