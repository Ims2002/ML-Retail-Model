# Online Retail II — Probabilidad de Recompra

Modelo de clasificación binaria para predecir la **probabilidad de que un cliente vuelva a comprar** en un comercio retail online (UK, 2009–2011). Sirve para priorizar acciones de fidelización (alta probabilidad) o de retención (baja probabilidad).

> Ejercicio práctico del curso de Machine Learning. Entregables: notebook + presentación (5 slides).

## Estructura del repositorio

```
.
├── data/
│   ├── raw/                 # online_retail_II.xlsx (fuente, no modificar)
│   └── processed/           # datasets derivados (ignorados por git)
├── notebooks/
│   └── 01_EDA.ipynb         # análisis exploratorio inicial
├── src/                     # código reutilizable (loaders, features, modelo)
├── models/                  # modelos entrenados (ignorados por git)
├── reports/
│   ├── figures/             # gráficas para la presentación
│   └── presentation/        # .pptx final
├── docs/
│   └── enunciado_ejercicio.pdf
├── .vscode/                 # config compartida del proyecto
├── requirements.txt
└── README.md
```

## Setup

### 0. Inicializar git (una sola vez)

Desde PowerShell, en la raíz del repo. **Primero borra el `.git` parcial** que quedó de la sesión anterior (si existe), luego inicializa limpio:

```powershell
if (Test-Path .git) { Remove-Item -Recurse -Force .git }
git init -b main
git config user.email "imsmorsell2002@gmail.com"
git config user.name "Ivan"
git add .
git commit -m "chore: initial project scaffold"
```

### 1. Crear entorno virtual

Desde PowerShell, en la raíz del repo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea el script de activación:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 2. Registrar el kernel para Jupyter

```powershell
python -m ipykernel install --user --name online-retail --display-name "Python (online-retail)"
```

### 3. Abrir en VSCode

```powershell
code .
```

VSCode debería detectar `.venv/` automáticamente. Si no, abre la paleta (`Ctrl+Shift+P`) → "Python: Select Interpreter" → elige `.\.venv\Scripts\python.exe`.

## Plan de trabajo

1. **EDA** (`notebooks/01_EDA.ipynb`) — nulos, duplicados, cancelaciones (Invoice empieza por "C"), outliers, distribución por país.
2. **Construcción del target** — fecha de corte; etiquetar 1 si el cliente recompra después, 0 si no.
3. **Feature engineering** — RFM (Recency, Frequency, Monetary), ticket medio, diversidad de productos, país, estacionalidad.
4. **Modelado** — baseline (LogReg) + GBM (XGBoost / LightGBM / CatBoost).
5. **Optimización** — Optuna o GridSearch.
6. **Evaluación** — AUC, curva ROC, matriz de confusión, calibración.
7. **Explicabilidad** — SHAP o feature importance nativa.
8. **Presentación** — 5 slides en `reports/presentation/`.

## Dataset

`online_retail_II.xlsx` (1.067.371 filas, 2 hojas).

| Columna       | Tipo     | Descripción                                                    |
|---------------|----------|----------------------------------------------------------------|
| Invoice       | nominal  | Nº factura. Si empieza por "C" es cancelación.                 |
| StockCode     | nominal  | Código de producto.                                            |
| Description   | nominal  | Nombre del producto.                                           |
| Quantity      | numérico | Unidades por línea (puede ser negativo en cancelaciones).      |
| InvoiceDate   | datetime | Fecha y hora de la transacción.                                |
| Price         | numérico | Precio unitario (£).                                           |
| Customer ID   | nominal  | Identificador de cliente (24% nulos → revisar).                |
| Country       | nominal  | País del cliente (mayoría UK).                                 |

Periodo: 01/12/2009 — 09/12/2011.

## Entregables

- **Notebook** (`notebooks/`) — 7 puntos.
- **Presentación** (`reports/presentation/`) — 3 puntos. 5 slides: objetivos/hipótesis, descriptivo, modelo, conclusiones, próximos pasos.
