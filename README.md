# playground-series-s6e8 — Predicting Smartphone Addiction

[Русский](#русский) · [English](#english)

Competition: [playground-series-s6e8](https://www.kaggle.com/competitions/playground-series-s6e8)

| | Score |
|---|---|
| Public LB | **0.97100** |
| Blend OOF (CV) | ~0.96966 |

---

## Русский

Бинарная классификация: вероятность `addicted_label`.  
Метрика: **ROC-AUC** (больше — лучше).

### Подход

1. Публичная библиотека выровненных OOF/test-предсказаний (74 модели на одном `StratifiedKFold(5, shuffle=True, random_state=42)`)
2. Опционально — factorization-machine члены той же схемы CV
3. Meta-model: **LogisticRegression** в logit-пространстве (float64)
4. Nested CV для честной оценки OOF, финальный fit на всём train для `submission.csv`

### Структура

```
blend_oof.py          # основной стек OOF-библиотеки → submission.csv
blend_lib_fm.py       # библиотека + FM members
train_ensemble.py     # локальный baseline (HistGradientBoosting)
train_fast_xgb.py     # локальный baseline (XGBoost)
validate_submission.py
requirements.txt
data/                 # не в git — скачать отдельно
oof_library/          # не в git — публичный датасет OOF
fm_lattice/           # не в git — опционально
```

### Данные

1. Соревнование → [Data](https://www.kaggle.com/competitions/playground-series-s6e8/data) → `train.csv`, `test.csv`, `sample_submission.csv` в `data/`
2. OOF library → [s6e8-oof-library-47-models](https://www.kaggle.com/datasets/szymonkapiski/s6e8-oof-library-47-models) → распаковать в `oof_library/`
3. (Опционально) FM members → [s6e8-fm-lattice-blend-members](https://www.kaggle.com/datasets/raykkretzschmar/s6e8-fm-lattice-blend-members) → `fm_lattice/`

### Запуск

```bash
pip install -r requirements.txt
python blend_oof.py
# или
python blend_lib_fm.py
python validate_submission.py
```

Результат: `submission.csv` (`id`, `addicted_label`).

### Стек

Python, pandas, numpy, scipy, scikit-learn, pyarrow.

---

## English

Binary classification: probability of `addicted_label`.  
Metric: **ROC-AUC** (higher is better).

### Approach

1. Public library of aligned OOF/test predictions (74 models on one `StratifiedKFold(5, shuffle=True, random_state=42)`)
2. Optional factorization-machine members on the same CV scheme
3. Meta-model: **LogisticRegression** in logit space (float64)
4. Nested CV for honest OOF; full-data fit for the final `submission.csv`

### Layout

```
blend_oof.py          # main OOF-library stack → submission.csv
blend_lib_fm.py       # library + FM members
train_ensemble.py     # local baseline (HistGradientBoosting)
train_fast_xgb.py     # local baseline (XGBoost)
validate_submission.py
requirements.txt
data/                 # not in git — download separately
oof_library/          # not in git — public OOF dataset
fm_lattice/           # not in git — optional
```

### Data

1. Competition → [Data](https://www.kaggle.com/competitions/playground-series-s6e8/data) → put CSVs in `data/`
2. OOF library → [s6e8-oof-library-47-models](https://www.kaggle.com/datasets/szymonkapiski/s6e8-oof-library-47-models) → extract to `oof_library/`
3. (Optional) FM members → [s6e8-fm-lattice-blend-members](https://www.kaggle.com/datasets/raykkretzschmar/s6e8-fm-lattice-blend-members) → `fm_lattice/`

### Run

```bash
pip install -r requirements.txt
python blend_oof.py
# or
python blend_lib_fm.py
python validate_submission.py
```

Writes `submission.csv` (`id`, `addicted_label`).

### Stack

Python, pandas, numpy, scipy, scikit-learn, pyarrow.
