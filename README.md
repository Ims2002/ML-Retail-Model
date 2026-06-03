# Online Retail II — Probabilidad de Recompra

Modelo de clasificación binaria para predecir la **probabilidad de que un cliente vuelva a comprar** en un comercio retail online (UK, 2009–2011). El score se usa para priorizar acciones de fidelización (alta probabilidad) o de retención (baja probabilidad).

> Ejercicio práctico del curso de Machine Learning · Master de Evolve.

---

## TL;DR

| | |
|---|---|
| **Modelo ganador** | **LightGBM** (Gradient Boosting) |
| **ROC AUC (test)** | **0,820** |
| **Tasa de recompra base** | 52,0 % (target balanceado) |
| **Variable nº 1** | `recency_days` (días desde la última compra) |
| **Propuesta de uso** | Segmentación por deciles · acciones diferenciadas en top/bottom 10 % |

---

## Estructura del repositorio

```
.
├── data/
│   ├── raw/                 # online_retail_II.xlsx (fuente, no modificar)
│   └── processed/           # datasets derivados (ignorados por git)
├── notebooks/
│   ├── 01_EDA.ipynb         # análisis exploratorio (53 celdas)
│   └── 02_Modeling.ipynb    # target + features + tuning + SHAP (58 celdas)
├── src/                     # módulos reusables: data_loader, features, model
├── models/                  # modelos entrenados (ignorados por git)
├── reports/
│   ├── figures/             # gráficas exportadas para la presentación
│   └── presentation/        # .pptx final
├── docs/
│   └── enunciado_ejercicio.pdf
│   
├── .vscode/                 # config compartida del proyecto
├── requirements.txt
└── README.md
```

---

## Dataset

`online_retail_II.xlsx` (1.067.371 filas × 8 columnas, 2 hojas).

| Columna       | Tipo     | Descripción                                                    |
|---------------|----------|----------------------------------------------------------------|
| Invoice       | nominal  | Nº factura. Si empieza por "C" es cancelación.                 |
| StockCode     | nominal  | Código de producto.                                            |
| Description   | nominal  | Nombre del producto.                                           |
| Quantity      | numérico | Unidades por línea (puede ser negativo en cancelaciones).      |
| InvoiceDate   | datetime | Fecha y hora de la transacción.                                |
| Price         | numérico | Precio unitario (£).                                           |
| Customer ID   | nominal  | Identificador de cliente (22,77 % nulos → excluidos).          |
| Country       | nominal  | País del cliente (mayoría UK).                                 |

Periodo: **01/12/2009 — 09/12/2011** (~24 meses).

---

## Resumen del EDA (`01_EDA.ipynb`)

### Calidad de datos detectada

| Aspecto                              | Valor                          | Acción                                              |
|--------------------------------------|--------------------------------|-----------------------------------------------------|
| `Customer ID` nulos                  | 243.007 (**22,77 %**)          | Excluir — sin ID no se puede etiquetar recompra      |
| `Description` nulos                  | 4.382 (0,41 %)                 | Ignorar — modelamos a nivel cliente                  |
| Duplicados exactos                   | 34.335 (3,22 %)                | Eliminar                                            |
| Cancelaciones (`Invoice` "C…")       | 19.494 (1,83 %)                | Excluir del modelo principal (candidata feature v2) |
| `Quantity ≤ 0`                       | 22.950                         | Excluir                                             |
| `Price ≤ 0`                          | 6.207 (5 negativos, 6.202 ceros) | Excluir                                           |
| `StockCode` no estándar              | 10.739 (POST, DOT, M, BANK CHARGES…) | Excluir — son ajustes contables, no producto  |
| Outliers `Quantity`                  | mediana 3 · P99 = 100 · max **80.995** | Aplicar `log1p`; considerar capping en modelo |
| Outliers `Price`                     | mediana 2,10 £ · P99 = 18 £ · max **38.970 £** | Aplicar `log1p`; revisar registros extremos |

### Volumetría tras limpieza

| Métrica              | Valor      |
|----------------------|------------|
| Filas modelables     | ~776 k     |
| Clientes únicos      | 5.861      |
| Tickets únicos       | 53.628     |
| Productos únicos     | 5.305      |
| Países               | 43 (**UK = 92 %**) |

### Distribución temporal

| Año  | Filas    | Tickets | Clientes |
|------|---------:|--------:|---------:|
| 2009 | 45.228   | 2.330   | 1.045    |
| 2010 | 522.714  | 27.423  | 4.289    |
| 2011 | 499.429  | 23.875  | 4.244    |

Estacionalidad clara con **pico pre-Navidad** (oct–nov) y valle estival → tener en cuenta al elegir la fecha de corte para construir el target.

---

## Resumen del modelado (`02_Modeling.ipynb`)

### Estrategia de validación

- **Cutoff date**: `2011-06-09`. Pre-cutoff (~18 meses) → features; post-cutoff (6 meses) → target.
- **Target**: `repurchased ∈ {0,1}` — 1 si el cliente compra al menos una vez en los 6 meses posteriores al cutoff.
- **Split**: 75 / 25 train-test a nivel cliente, **estratificado por target** (sin data leakage: el preprocessing va dentro del `Pipeline` y se ajusta solo con train).
- **Desbalanceo**: gestionado con `class_weight='balanced'` / `scale_pos_weight` / `auto_class_weights='Balanced'` — preferido sobre SMOTE para no descalibrar el output como probabilidad.

### Features construidas (19 por cliente)

| Grupo | Variables | Intuición |
|---|---|---|
| **RFM base** | `recency_days`, `frequency`, `n_lines`, `monetary`, `avg_ticket`, `max_ticket`, `n_products`, `avg_qty`, `tenure_days`, `avg_days_between` | Cuánto, cuándo y qué compra el cliente |
| **Devoluciones** | `n_cancellations`, `return_rate` | Clientes que devuelven sistemáticamente |
| **Diversidad** | `product_entropy_norm`, `top_product_share` | ¿Compra siempre lo mismo o explora el catálogo? |
| **Estacionalidad** | `month_sin`, `month_cos`, `pct_q4`, `pct_december` | Cliente "navideño" vs regular (codificación cíclica del mes) |
| **Geografía** | `country` | OHE con `min_frequency=20` (países raros se agrupan) |

### Pipeline de preprocesamiento

- `log1p` + `StandardScaler` para variables con cola larga (todas las monetarias y de conteo).
- `StandardScaler` para ratios y señales cíclicas.
- `OneHotEncoder(min_frequency=20, handle_unknown='infrequent_if_exist')` para `country`.
- Todo encapsulado en `ColumnTransformer` → mismo preprocessor reutilizado en los 5 modelos.

### Optimización (Optuna)

- **Sampler**: `TPESampler` (búsqueda bayesiana).
- **CV interna del tuning**: 3-fold estratificado (acelera frente a 5-fold sin perder señal).
- **`N_TRIALS = 30`** por GBM, 20 para LogReg.
- **Métrica de optimización**: ROC AUC.

### Métricas evaluadas en hold-out

| Métrica | Por qué |
|---|---|
| **ROC AUC** | Métrica primaria del enunciado. Ranking, invariante a umbral |
| **PR AUC** | Complementa al ROC si el desbalanceo se agudiza |
| **F1 @ 0.5** | Sanity check operativo si se aplica con umbral fijo |
| **Brier score** | Calidad de la probabilidad (clave si se usa el score para priorizar) |

### Explicabilidad

- SHAP `TreeExplainer` sobre el modelo ganador.
- Dos lecturas: importancia global (barplot top-15) + beeswarm con direccionalidad.

### Persistencia

- Modelo ganador serializado en `models/best_model_lightgbm.joblib` con `joblib.dump`.
- El pipeline guardado incluye preprocessor + clasificador → puede aplicarse directamente a datos crudos sin re-procesar.

---

## Resultados finales

| Métrica (test hold-out) | Valor |
|---|---|
| **Modelo ganador** | **LightGBM** (Gradient Boosting) |
| ROC AUC | **0,820** |
| PR AUC | 0,849 |
| F1 @ 0,5 | 0,719 |
| Brier score | 0,175 |

Comparativa de los 4 modelos tuneados (ROC AUC test):

| Modelo | ROC AUC |
|---|---|
| LightGBM | 0,820 |
| CatBoost | 0,819 |
| XGBoost | 0,817 |
| LogReg | 0,812 |

Volumetría final del modelado: **4.951 clientes elegibles** (con compra pre-cutoff), **52,0 %** recompradores en los 6 meses siguientes — target balanceado. Split 75/25 (Train: 3.713 · Test: 1.238).

---

## Presentación (`reports/presentation/`)

`Online_Retail_II_Recompra.pptx` — 5 slides estilo corporativo limpio (paleta navy + coral, fondo blanco):

1. **Objetivos e hipótesis** — el reto, hipótesis y tabla de exclusiones del dataset.
2. **Descriptivo** — KPIs del histórico + 2 placeholders (revenue diario, top países).
3. **El modelo** — hero stat AUC 0,82, comparativa de 4 modelos tuneados + placeholder SHAP.
4. **Conclusiones y propuesta de uso** — 3 tiers (Top decil / Banda media / Bottom decil) + take-aways de negocio.
5. **Próximos pasos** — 5 iniciativas de mejora en grid 2×3.

---

## Cómo ejecutar el proyecto

```powershell
# 1. Setup (sólo la primera vez)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name online-retail --display-name "Python (online-retail)"

# 2. Inicializar git (sólo la primera vez)
if (Test-Path .git) { Remove-Item -Recurse -Force .git }
git init -b main
git config user.email "imsmorsell2002@gmail.com"
git config user.name "Ivan"
git add .
git commit -m "chore: initial project scaffold"

# 3. Orden de ejecución
#    notebooks/01_EDA.ipynb       → genera data/processed/online_retail.pkl
#    notebooks/02_Modeling.ipynb  → entrena, evalúa y guarda models/best_model_*.joblib
```

> **Tiempo orientativo de ejecución de `02_Modeling.ipynb`**: ~15–25 min en una laptop estándar con `N_TRIALS=30`. Para iteración rápida bajar a 15; para resultados finales subir a 60–100.

---

## Stack

Python 3.11 · pandas · numpy · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · SHAP · matplotlib · seaborn · jupyter · joblib · python-pptx.
