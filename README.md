# Online Retail II — Probabilidad de Recompra

Modelo de clasificación binaria para predecir la **probabilidad de que un cliente vuelva a comprar** en un comercio retail online (UK, 2009–2011). Sirve para priorizar acciones de fidelización (alta probabilidad) o de retención (baja probabilidad).


## Estructura del repositorio

```
.
├── data/
│   ├── raw/                 # online_retail_II.xlsx (fuente, no modificar)
│   └── processed/           # datasets derivados (ignorados por git)
├── notebooks/
│   ├── 01_EDA.ipynb         # análisis exploratorio
│   └── 02_Modeling.ipynb    # target + features + tuning + SHAP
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
| Filas modelables     | ~780–800 k |
| Clientes únicos      | 5.942      |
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

### Decisiones documentadas para la presentación

- **Excluimos**: tickets sin `Customer ID`, cancelaciones, cantidades/precios no positivos, `StockCode` administrativos, duplicados exactos.
- **Mantenemos**: la variable `Country` (aunque UK domine), todos los clientes mayoristas (outliers legítimos).
- **Transformaciones previstas**: `log1p` para `Quantity`, `Price`, `Monetary`, `Frequency` (sesgo extremo a la derecha).
- **Correlaciones RFM** — `frequency`, `monetary` y `n_products` están muy correlacionadas → ojo con multicolinealidad si usamos modelos lineales (los GBM son robustos).

## Resumen del modelado (`02_Modeling.ipynb`)

### Estrategia de validación

- **Cutoff date**: `2011-06-09`. Pre-cutoff (~18 meses) → features; post-cutoff (6 meses) → target.
- **Target**: `repurchased ∈ {0,1}` — 1 si el cliente compra al menos una vez en los 6 meses posteriores al cutoff.
- **Split**: 75 / 25 train-test a nivel cliente, **estratificado por target** (sin data leakage: el preprocessing va dentro del `Pipeline` y se ajusta solo con train).
- **Desbalanceo**: gestionado con `class_weight='balanced'` / `scale_pos_weight` / `auto_class_weights='Balanced'` — preferido sobre SMOTE para no descalibrar el output como probabilidad.

### Features construidas (~20 por cliente)

| Grupo | Variables | Intuición |
|---|---|---|
| **RFM base** | `recency_days`, `frequency`, `n_lines`, `monetary`, `avg_ticket`, `max_ticket`, `n_products`, `avg_qty`, `tenure_days`, `avg_days_between` | Cuánto, cuándo y qué compra el cliente |
| **Devoluciones** | `n_cancellations`, `return_rate` | Clientes "problemáticos" — devuelven sistemáticamente |
| **Diversidad** | `product_entropy_norm`, `top_product_share` | ¿Compra siempre lo mismo o explora el catálogo? |
| **Estacionalidad** | `month_sin`, `month_cos`, `pct_q4`, `pct_december` | Cliente "navideño" vs regular (codificación cíclica del mes) |
| **Geografía** | `country` | OHE con `min_frequency=20` (los países raros se agrupan) |

### Pipeline de preprocesamiento

- `log1p` + `StandardScaler` para variables con cola larga (todas las monetarias y de conteo).
- `StandardScaler` para ratios y señales cíclicas.
- `OneHotEncoder(min_frequency=20, handle_unknown='infrequent_if_exist')` para `country`.
- Todo encapsulado en `ColumnTransformer` → mismo preprocessor reutilizado en los 5 modelos.

### Modelos comparados

| Modelo | Rol |
|---|---|
| `DummyClassifier` | Sanity check (predicción de clase mayoritaria) |
| `LogisticRegression` | Baseline interpretable, exige escalado |
| `LightGBM` | GBM rápido, robusto a outliers, suele ganar en tabulares |
| `XGBoost` | Segundo GBM para confirmar el resultado de LightGBM |
| `CatBoost` | Tercer GBM, especialmente bueno con categóricas |

### Optimización de hiperparámetros (Optuna)

- **Sampler**: `TPESampler` (búsqueda bayesiana, más eficiente que random/grid).
- **CV interna del tuning**: 3-fold estratificado (acelera frente a 5-fold sin perder señal).
- **`N_TRIALS = 30`** por GBM (LightGBM, XGBoost, CatBoost), 20 para LogReg. Configurable.
- **Métrica de optimización**: ROC AUC (la pide el enunciado).

### Métricas evaluadas en hold-out de test

| Métrica | Por qué |
|---|---|
| **ROC AUC** | Métrica primaria del enunciado. Ranking, invariante a umbral |
| **PR AUC** | Más informativa si el desbalanceo crece; complementa al ROC |
| **F1 @ 0.5** | Sanity check operativo si se aplica con umbral fijo |
| **Brier score** | Calidad de la probabilidad (clave si se usa el score para priorizar acciones) |

### Explicabilidad

- SHAP `TreeExplainer` (o `LinearExplainer` si LogReg gana) sobre el modelo ganador.
- Dos lecturas: importancia global (barplot top-15) + beeswarm con direccionalidad.

### Persistencia

- Modelo ganador serializado en `models/best_model_<nombre>.joblib` con `joblib.dump`.
- El pipeline guardado incluye preprocessor + clasificador → puede aplicarse directamente a nuevos datos crudos sin re-procesar.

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
