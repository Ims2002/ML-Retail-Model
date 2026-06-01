"""Entrenamiento y evaluación de modelos de clasificación."""

from dataclasses import dataclass
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report


@dataclass
class TrainResult:
    model: object
    auc_train: float
    auc_test: float
    report: str


def train_eval(model, X: pd.DataFrame, y: pd.Series, test_size: float = 0.25,
               random_state: int = 42) -> TrainResult:
    """Entrena un modelo y devuelve métricas básicas (AUC + classification report)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model.fit(X_train, y_train)

    proba_train = model.predict_proba(X_train)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= 0.5).astype(int)

    return TrainResult(
        model=model,
        auc_train=roc_auc_score(y_train, proba_train),
        auc_test=roc_auc_score(y_test, proba_test),
        report=classification_report(y_test, pred_test),
    )
