from datetime import datetime

from pyspark.sql import SparkSession
import pytest

from clients_segmentation.dataset import clean_cancellations, clean_transactions
from clients_segmentation.features import FEATURE_COLS, build_snapshot_features


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.appName("tests_clients_segmentation")
        .master("local[2]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def _raw_sample(spark):
    rows = [
        # Valid purchase
        ("500001", "85123A", "ITEM A", 2, datetime(2011, 1, 10, 10, 0), 5.0, 1001.0, "United Kingdom"),
        # Exact duplicate of above
        ("500001", "85123A", "ITEM A", 2, datetime(2011, 1, 10, 10, 0), 5.0, 1001.0, "United Kingdom"),
        # Unknown customer
        ("500002", "85123A", "ITEM A", 1, datetime(2011, 1, 11, 10, 0), 5.0, None, "United Kingdom"),
        # Cancellation
        ("C500003", "85123A", "ITEM A", -1, datetime(2011, 1, 12, 10, 0), 5.0, 1001.0, "United Kingdom"),
        # Non-positive quantity
        ("500004", "85123A", "ITEM A", 0, datetime(2011, 1, 13, 10, 0), 5.0, 1002.0, "France"),
        # Non-product code
        ("500005", "POST", "POSTAGE", 1, datetime(2011, 1, 14, 10, 0), 18.0, 1002.0, "France"),
        # Valid purchase customer 1002
        ("500006", "22423", "ITEM B", 3, datetime(2011, 2, 1, 12, 0), 10.0, 1002.0, "France"),
        # Future purchase customer 1001 (after cutoff 2011-06-01 -> repurchased = churn 0)
        ("500007", "22423", "ITEM B", 1, datetime(2011, 7, 1, 12, 0), 10.0, 1001.0, "United Kingdom"),
    ]
    cols = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    ]
    return spark.createDataFrame(rows, cols)


def test_clean_transactions_and_cancellations(spark):
    raw = _raw_sample(spark)
    tx = clean_transactions(raw)
    canc = clean_cancellations(raw)

    assert tx.count() == 3
    total_by_inv = {r["invoice_no"]: r["total_price"] for r in tx.select("invoice_no", "total_price").collect()}
    assert total_by_inv["500001"] == pytest.approx(10.0)
    assert total_by_inv["500006"] == pytest.approx(30.0)

    assert canc.count() == 1
    row = canc.first()
    assert row["invoice_no"] == "C500003"
    assert row["returned_amount"] == pytest.approx(5.0)
    assert row["customer_id"] == 1001


def test_build_snapshot_features_no_leakage(spark):
    raw = _raw_sample(spark)
    tx = clean_transactions(raw)
    canc = clean_cancellations(raw)

    snap = build_snapshot_features(
        tx,
        canc,
        cutoff_str="2011-06-01",
        split="test",
        lookback_days=365,
        horizon_days=90,
        include_label=True,
    )
    rows = {r["customer_id"]: r.asDict() for r in snap.collect()}

    assert set(rows.keys()) == {1001, 1002}
    # Customer 1001: 1 purchase before cutoff (10.0) + 1 cancellation -> rate 0.5, repurchased -> churn 0
    assert rows[1001]["frequency"] == pytest.approx(1.0)
    assert rows[1001]["monetary"] == pytest.approx(10.0)
    assert rows[1001]["n_cancellations"] == pytest.approx(1.0)
    assert rows[1001]["cancellation_rate"] == pytest.approx(0.5)
    assert rows[1001]["churn"] == pytest.approx(0.0)

    # Customer 1002: 1 purchase before cutoff (30.0), 0 cancellations, no future purchase -> churn 1
    assert rows[1002]["frequency"] == pytest.approx(1.0)
    assert rows[1002]["monetary"] == pytest.approx(30.0)
    assert rows[1002]["n_cancellations"] == pytest.approx(0.0)
    assert rows[1002]["cancellation_rate"] == pytest.approx(0.0)
    assert rows[1002]["is_uk"] == pytest.approx(0.0)
    assert rows[1002]["churn"] == pytest.approx(1.0)

    # All expected feature columns exist and have no nulls
    for col_name in FEATURE_COLS:
        assert col_name in snap.columns
        assert snap.filter(f"{col_name} IS NULL").count() == 0
