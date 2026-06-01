"""Feature engineering por cliente: RFM y derivadas."""

from datetime import datetime
import pandas as pd


def build_customer_features(df: pd.DataFrame, cutoff_date: datetime) -> pd.DataFrame:
    """Construye features RFM por cliente usando solo datos < cutoff_date.

    Devuelve un DataFrame indexado por Customer ID.
    """
    pre = df[df["InvoiceDate"] < cutoff_date].copy()
    pre["Revenue"] = pre["Quantity"] * pre["Price"]

    grouped = pre.groupby("Customer ID").agg(
        recency_days=("InvoiceDate", lambda s: (cutoff_date - s.max()).days),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
        avg_ticket=("Revenue", "mean"),
        n_products=("StockCode", "nunique"),
        first_purchase=("InvoiceDate", "min"),
        country=("Country", lambda s: s.mode().iloc[0]),
    )
    grouped["tenure_days"] = (cutoff_date - grouped["first_purchase"]).dt.days
    return grouped.drop(columns="first_purchase")


def build_target(df: pd.DataFrame, cutoff_date: datetime) -> pd.Series:
    """1 si el cliente compra después de cutoff_date, 0 si no.

    Devuelve una Serie indexada por Customer ID.
    """
    post = df[df["InvoiceDate"] >= cutoff_date]
    repurchased = set(post["Customer ID"].unique())
    all_customers = df["Customer ID"].unique()
    return pd.Series(
        {cid: int(cid in repurchased) for cid in all_customers},
        name="repurchased",
    )
