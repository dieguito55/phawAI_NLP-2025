# PHAWAI · EmoEvent (ES) · 3 modelos — Informe

**Autor:** Juan Diego Canaza Paucara

## Objetivo
Estudio exploratorio con 3 enfoques para clasificar emociones en *EmoEvent* (español):
1. **TF‑IDF + LinearSVM**
2. **BiLSTM (PyTorch)**
3. **BERT‑es** (`dccuchile/bert-base-spanish-wwm-cased`, fine-tuning)

## Datos
- Splits oficiales: https://github.com/fmplaza/EmoEvent/tree/master/splits/es
- Columnas típicas: `id, event, tweet, offensive, emotion` (en `test.tsv` la columna `emotion` puede faltar; en ese caso se evalúa sobre `dev`).

## Cómo correr en Colab
1) Abrir el notebook `PHAWAI_EmoEvent_JuanDiego_v2.ipynb`.
2) Ejecutar la sección **0) Instalación**.
3) Ejecutar las celdas en orden.

> **GPU recomendada** para BERT. Si no hay GPU, el entrenamiento será más lento (el cuaderno está preparado para CPU también).

## Resultados y entregables
- **Métricas por emoción** (precisión, recuperación, F1) y **matrices de confusión** por modelo.
- **Análisis por evento** (Macro‑F1 por evento) y CSVs en `outputs/`:
  - `resumen_modelos.csv`
  - `metricas_por_clase.csv`
  - `metricas_por_evento.csv`

## Notas técnicas
- SVM usa unión de n‑grams: caracteres (3–5) + palabras (1–2) con `class_weight='balanced'`.
- BiLSTM con *sampler* balanceado y **parada temprana por Macro‑F1**.
- BERT‑es con `eval_strategy='epoch'`, `processing_class=tokenizer` y `dataloader_pin_memory=False` (Transformers recientes).
- Limpieza robusta de `tweet` para evitar problemas con `TfidfVectorizer`.

## Reproducibilidad (local)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements_PHAWAI_v2.txt
jupyter lab
```

## Licencia
Uso académico/educativo. Citar la fuente del dataset (EmoEvent).
