# src — скрипты проекта

Запуск из корня репозитория: `python src/<папка>/<скрипт>.py`. Скрипты в `training` без флага `--allow-training` ничего не обучают.

## data — Фолды и входы для обучения

| Скрипт | Что делает |
|---|---|
| `prepare_training.py` | Зафиксировать реальные фолды и собрать входы для обучения SMS и Cars. |
| `annotation_sets.py` | Наборы задач и пути артефактов ручной разметки. |
| `materialize_cars.py` | Download selected Open Images pictures and prepare a YOLO input for one fold. |

## labeling — Разметка, предразметка, сверка

| Скрипт | Что делает |
|---|---|
| `build_car_enrichment.py` | Сбор реальных фотографий автомобилей для ручного обогащения подвыборки Open Images (класс Car). |
| `build_sms_enrichment.py` | Сбор реальных SMS для ручного обогащения UCI SMS Spam Collection. |
| `finalize_enrichment.py` | Утверждение собранных данных после визуальной проверки и подготовка пилотной разметки. |
| `contact_sheet.py` | Контактный лист для визуальной проверки кандидатов: миниатюры с номерами в сетке. |
| `check_exports.py` | Проверка выгрузки Label Studio перед расчётом согласия (codebook v1.2, приложение Б). |
| `agreement.py` | Согласие двух аннотаторов по выгрузкам Label Studio (Export -> JSON) — codebook v1.2, раздел 9. |
| `build_gold.py` | Итоговая (gold) разметка после сверки — codebook v1.1, раздел 9, шаг 4. |
| `prepare_scibox.py` | Предразметка и перенос пилота. Машинные результаты хранятся как predictions. |
| `prelabel_cars.py` | YOLO26n: предложения рамок Cars, отдельно от ручных аннотаций. |
| `refine_car_attributes.py` | Propose Cars attributes using the human gold pilot and visual checks of new frames. |
| `export_proposal_review.py` | Export real dashboard decisions as assistant-assisted review, never as A/B agreement. |

## synthetic — Генерация синтетики

| Скрипт | Что делает |
|---|---|
| `generate_colab.py` | Generate candidate batches using public, keyless models; never auto-accept. |
| `generate_sms_synthetic.py` | Build a deterministic SMS synthetic dataset and assign safe augmentations per fold. |
| `synthetic_pilot.py` | Produce a local synthetic pilot and validate incoming batches. Run from frame203. |

## training — Код обучения (отключён по умолчанию, нужен --allow-training)

| Скрипт | Что делает |
|---|---|
| `run_cars_experiment.py` | Train/evaluate one prepared Cars variant with a fixed common configuration. |
| `run_sms_experiments.py` | Run both SMS experiments on saved folds and a validated synthetic input. |

## inference — Предсказания по сохранённым весам

| Скрипт | Что делает |
|---|---|
| `predict_cars_examples.py` | Инференс сохранённых весов YOLO на тестовых кадрах Cars. Обучения нет. |

## reports — Таблицы, графики, FID, t-SNE

| Скрипт | Что делает |
|---|---|
| `make_figures.py` | (описание не заполнено) |
| `make_summary.py` | (описание не заполнено) |
| `build_artifact_registry.py` | Реестр экспериментов и артефактов по уже выполненным запускам. |
| `compute_fid.py` | (описание не заполнено) |
| `embed_cars.py` | (описание не заполнено) |
| `plot_tsne_cars.py` | (описание не заполнено) |

## _archive — Устаревшее (не используется)

| Скрипт | Что делает |
|---|---|
| `pack_december.py` | Create portable files for review and SciBox without exposing the original exports' accounts. |
