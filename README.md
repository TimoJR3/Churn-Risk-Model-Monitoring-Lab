<picture>
  <source media="(max-width: 640px) and (prefers-reduced-motion: reduce)" srcset="assets/portfolio/churn-mobile.jpg">
  <source media="(max-width: 640px)" srcset="assets/portfolio/churn-mobile.gif">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/portfolio/churn.jpg">
  <img alt="Churn Risk &amp; Model Monitoring Lab — прогноз оттока и мониторинг модели" src="assets/portfolio/churn.gif" width="100%">
</picture>

Построил модель риска оттока для сервиса с подпиской. На отложенной выборке
Random Forest нашёл **35 из 47 ушедших пользователей**. Данные синтетические,
всего 2 000 пользователей, доля оттока — 11,65%.

Python · scikit-learn · FastAPI · PostgreSQL · Streamlit

## Результаты

![Метаданные и метрики модели в дашборде](docs/images/dashboard-model.jpg)

Отложенная выборка (400 пользователей, 47 ушедших), порог 0,5:

| ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|
| 0,841 | 0,745 (35 из 47) | 0,385 | 0,507 | 0,83 |

<picture>
  <source media="(max-width: 640px) and (prefers-reduced-motion: reduce)" srcset="assets/portfolio/insight-mobile.jpg">
  <source media="(max-width: 640px)" srcset="assets/portfolio/insight-mobile.gif">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/portfolio/insight.jpg">
  <img alt="Модель отнесла 91 пользователя к группе риска. Из них 35 ушли и 56 остались. Ещё 12 ушедших модель пропустила." src="assets/portfolio/insight.gif" width="100%">
</picture>

Модель отнесла к группе риска **91 пользователя**. Из них **35 ушли и 56 остались**.
Доля ушедших в этой группе в 3,3 раза выше, чем во всей контрольной выборке
(38,5% против 11,75%). При выборе порога я бы сравнил стоимость 56 лишних
контактов с потерями от 12 пропущенных уходов.

### Выбор модели

| Модель | ROC-AUC, 5-fold CV (mean ± std) |
|---|---|
| **Random Forest** (выбрана) | **0,845 ± 0,040** |
| Logistic Regression | 0,844 ± 0,043 |
| HistGradientBoosting | 0,809 ± 0,032 |

- Главные признаки: `feature_usage_score` (0,18), `activity_score` (0,17), `days_active_last_30` (0,14) — отток определяется вовлечённостью, а не тарифом или страной.
- PSI между train и validation по всем 13 числовым признакам < 0,1 (статус `stable`, максимум 0,044 у `monthly_fee`): разбиение без перекоса, та же функция PSI работает в API мониторинга.

<picture>
  <source media="(max-width: 640px) and (prefers-reduced-motion: reduce)" srcset="assets/portfolio/analysis-mobile.jpg">
  <source media="(max-width: 640px)" srcset="assets/portfolio/analysis-mobile.gif">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/portfolio/analysis.jpg">
  <img alt="Каждый из 13 секторов обозначает один числовой признак. Максимальный PSI равен 0,044 у абонентской платы при пороге предупреждения 0,1." src="assets/portfolio/analysis.gif" width="100%">
</picture>

Источники чисел: [`artifacts/metrics.json`](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/artifacts/metrics.json), [`artifacts/feature_importance.csv`](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/artifacts/feature_importance.csv), [`artifacts/psi_train_vs_validation.csv`](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/artifacts/psi_train_vs_validation.csv). Метрики воспроизводятся командой `python -m app.ml.training`, PSI — `python -m app.monitoring.split_report`.

## Как устроено

[![CI](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/actions/workflows/ci.yml)

**Стек:** Python 3.11, pandas, scikit-learn, FastAPI, PostgreSQL, Streamlit, Docker Compose, pytest, Ruff, GitHub Actions.

API поддерживает одиночные и пакетные прогнозы. Результаты сохраняются
в PostgreSQL, а мониторинг дрейфа признаков использует PSI.

```text
синтетические данные -> preprocessing -> обучение (StratifiedKFold) -> artifacts
-> FastAPI: /predict, /predict/batch -> журнал прогнозов в PostgreSQL
-> /monitoring/summary, /monitoring/drift (PSI), /monitoring/quality -> Streamlit
```

- Признаки: активность за 30 дней, сессии, использование функций, давность входа, обращения в поддержку, неудачные платежи, тариф, страна; плюс производные (`activity_score`, `payment_risk_score`, `usage_per_session` и др.).
- API возвращает вероятность оттока, класс, группу риска (`low` / `medium` / `high`) и версию модели. Без артефактов модели отвечает 503, на лету не переобучается.
- В журнал прогнозов пишется хеш `user_id`, а не сам идентификатор.
- PSI: `stable` < 0,1 ≤ `warning` < 0,25 ≤ `drift`.

Подробнее: [архитектура](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/architecture.md), [карточка модели](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/model_card.md), [мониторинг](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/monitoring.md), [примеры API](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/api_examples.md), [EDA](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/eda_report.md), [словарь данных](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/data_dictionary.md), [сценарий демо](https://github.com/TimoJR3/Churn-Risk-Model-Monitoring-Lab/blob/main/docs/demo_script.md).

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env

python -m app.ml.generate_synthetic_data --n-users 2000 --seed 42
python -m app.ml.preprocessing
python -m app.ml.training
python -m app.monitoring.split_report

SAVE_PREDICTIONS=false uvicorn app.api.main:app --reload   # API без PostgreSQL
streamlit run dashboard/app.py
```

Всё вместе с PostgreSQL и журналом прогнозов: `docker compose up --build` → API <http://localhost:8000/docs>, дашборд <http://localhost:8501>.

Проверки (их же запускает CI): `python -m ruff check .`, `python -m pytest -q`, `docker compose config`, `docker build .`.

## Ограничения

- Данные синтетические, реального трафика нет.
- Порог 0,5 не подобран под стоимость ошибок, вероятности не калиброваны.
- Валидация случайным разбиением, а не по времени: датасет — один снимок.
- PSI считается по запросу; нет расписания, алертов, реестра моделей и автоматического переобучения.
