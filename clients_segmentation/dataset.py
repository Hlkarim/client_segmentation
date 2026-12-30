from pathlib import Path

from loguru import logger
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
import typer

from clients_segmentation.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from clients_segmentation.spark_session import get_spark

app = typer.Typer()

NON_PRODUCT_CODES = [
    "POST",
    "DOT",
    "M",
    "D",
    "BANK CHARGES",
    "PADS",
    "ADJUST",
    "AMAZONFEE",
    "TEST001",
    "TEST002",
    "CRUK",
]

COLUMNS = {
    "Invoice": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def _log_step(label: str, df: DataFrame) -> DataFrame:
    logger.info(f"{label}: {df.count():,} lignes")
    return df


def clean_transactions(df: DataFrame) -> DataFrame:
    df = df.select([F.col(src).alias(dst) for src, dst in COLUMNS.items()])
    df = _log_step("Lignes brutes", df)

    df = _log_step("Après suppression des doublons", df.dropDuplicates())
    df = _log_step(
        "Après suppression des clients inconnus",
        df.filter(F.col("customer_id").isNotNull()),
    )
    df = _log_step(
        "Après suppression des annulations",
        df.filter(~F.col("invoice_no").startswith("C")),
    )
    df = _log_step(
        "Après suppression quantités et prix <= 0",
        df.filter((F.col("quantity") > 0) & (F.col("unit_price") > 0)),
    )
    df = _log_step(
        "Après suppression des codes non-produits",
        df.filter(~F.col("stock_code").isin(NON_PRODUCT_CODES)),
    )

    return df.select(
        F.col("invoice_no"),
        F.col("stock_code"),
        F.col("description"),
        F.col("quantity"),
        F.col("invoice_date"),
        F.col("unit_price"),
        F.col("customer_id").cast("long").alias("customer_id"),
        F.col("country"),
        (F.col("quantity") * F.col("unit_price")).alias("total_price"),
    )


def clean_cancellations(df: DataFrame) -> DataFrame:
    """Extract clean cancellation/return lines (Invoice starting with 'C')."""
    df = df.select([F.col(src).alias(dst) for src, dst in COLUMNS.items()])
    df = df.dropDuplicates()
    df = df.filter(F.col("customer_id").isNotNull())
    df = df.filter(F.col("invoice_no").startswith("C"))
    df = df.filter((F.col("quantity") < 0) & (F.col("unit_price") > 0))
    df = df.filter(~F.col("stock_code").isin(NON_PRODUCT_CODES))
    logger.info(f"Annulations nettoyées: {df.count():,} lignes")

    return df.select(
        F.col("invoice_no"),
        F.col("stock_code"),
        F.col("description"),
        F.abs(F.col("quantity")).alias("quantity"),
        F.col("invoice_date"),
        F.col("unit_price"),
        F.col("customer_id").cast("long").alias("customer_id"),
        F.col("country"),
        (F.abs(F.col("quantity")) * F.col("unit_price")).alias("returned_amount"),
    )


@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "online_retail_II.csv",
    output_path: Path = INTERIM_DATA_DIR / "transactions_clean.parquet",
    cancellations_path: Path = INTERIM_DATA_DIR / "cancellations_clean.parquet",
):
    spark = get_spark("dataset")
    spark.sparkContext.setLogLevel("WARN")

    logger.info(f"Lecture de {input_path}")
    raw = spark.read.csv(str(input_path), header=True, inferSchema=True).cache()

    clean = clean_transactions(raw).cache()
    clean.write.mode("overwrite").parquet(str(output_path))
    logger.success(f"Données nettoyées écrites dans {output_path}")
    clean.unpersist()

    cancellations = clean_cancellations(raw).cache()
    cancellations.write.mode("overwrite").parquet(str(cancellations_path))
    logger.success(f"Annulations nettoyées écrites dans {cancellations_path}")
    cancellations.unpersist()

    raw.unpersist()
    spark.stop()


if __name__ == "__main__":
    app()
