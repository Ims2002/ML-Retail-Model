"""Carga y caché del dataset Online Retail II."""

from pathlib import Path
import pandas as pd

# Raíz del proyecto (un nivel por encima de src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "online_retail.parquet"


def load_raw(use_cache: bool = True) -> pd.DataFrame:
    """Carga el xlsx concatenando todas las hojas. Cachea en parquet."""
    if use_cache and CACHE_PATH.exists():
        return pd.read_parquet(CACHE_PATH)

    xl = pd.ExcelFile(RAW_PATH)
    df = pd.concat(
        [pd.read_excel(RAW_PATH, sheet_name=s) for s in xl.sheet_names],
        ignore_index=True,
    )

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PATH, index=False)
    return df


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza mínima: tipos, cancelaciones, nulos en Customer ID."""
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["IsCancellation"] = df["Invoice"].astype(str).str.startswith("C")
    df = df.dropna(subset=["Customer ID"])
    df["Customer ID"] = df["Customer ID"].astype(int)
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]
    return df
