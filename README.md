# Сравнение способов обогащения данных

## Карта проекта

- `src/` — скрипты по папкам (см. `src/README.md`)
- `notebooks/` — ноутбуки 01–08
- `docs/` — кодбук, реестры, архив
- `tools/review_app/` — приложение для проверки разметки
- `labeling/` — конфиги Label Studio, экспорты, скриншоты
- `report/` — LaTeX курсовой; `reports/` — таблицы и графики
- `work/` — рабочие данные, веса и результаты запусков (тяжёлое вне git)

Обучение моделей отключено по умолчанию (флаг `--allow-training`).


Курсовая работа по дисциплине «Фреймворки Python для анализа данных». МАИ, институт № 8, группа 203. Якунченков Кирилл Андреевич, Графов Григорий Павлович.

[Отчёт](report/main.pdf) · [Исходный текст](report/main.tex) · [Журнал](https://docs.google.com/spreadsheets/d/1wn3qrEvD4HWkhzXY1EhojdtxA9DBfmoZbLYiY-jBHgU/edit) · [Кодбук](docs/03_codebook_v1.3.pdf) · [Сводные результаты](notebooks/08_results_summary.ipynb)

## С чего начать

Все ноутбуки по умолчанию читают сохранённые результаты и ничего не обучают. Повторное обучение выключено флагами `RERUN = False` (ноутбук 03) и `RUN_TRAINING = False` (ноутбук 06).

| Что посмотреть | Где |
|---|---|
| Итоговое сравнение, интервалы, FID | [ноутбук 08](notebooks/08_results_summary.ipynb) |
| Обучение SMS: пайплайн, сходимость, перплексия, прогнозы | [ноутбук 03](notebooks/03_sms_training.ipynb) |
| Обучение Cars: состав вариантов, кривые, веса, примеры предсказаний | [ноутбук 06](notebooks/06_cars_training.ipynb) |
| Один запуск = одна строка (состав, seed, метрики, пути, хеши весов) | [docs/experiment_registry.csv](docs/experiment_registry.csv) |
| Где лежат веса, архивы и что не сохранилось | [docs/ARTIFACTS.md](docs/ARTIFACTS.md) |
| Проверка требований курсовой | [docs/TZ_compliance.md](docs/TZ_compliance.md) |

Порядок: 01 и 04 (исходные данные), 02 и 05 (пополнение), 07 (согласие аннотаторов), 03 и 06 (обучение), 08 (сводка).

Модели Cars: YOLO26n из `yolo26n.yaml`, случайная инициализация, 30 эпох, AdamW, `imgsz=640`, `batch=8`, `seed = 42 + номер фолда`. Веса `best.pt` и `last.pt` всех 35 запусков хранятся только на компьютере автора, контрольные суммы приведены в [docs/artifacts_sha256.csv](docs/artifacts_sha256.csv). Предсказания по ним: `python src/inference/predict_cars_examples.py --run fold1_full_R_S --verify` (только оценка, без обучения). SMS-пайплайн не сохранялся, поэтому предсказание на новом сообщении недоступно.

Ограничения: FID и проекции Cars рассчитаны только для fold 1; синтетика Cars общая для всех фолдов и не проверялась человеком; независимо двумя аннотаторами размечены только 60 SMS и 30 кадров пилота; обучающие выборки фолдов пересекаются, поэтому интервалы описательные. Запуск `fold1_small_R_H` остановлен на 15 из 30 эпох правилом `patience=10`.

## Результаты

Каждая модель обучена с нуля на семи вариантах данных и пяти групповых разбиениях. В таблице приведены средние значения на тестовой части.

| Вариант | SMS, macro-F1 | Cars, mAP50–95 |
|---|---:|---:|
| Малый исходный набор R | 0,9488 | 0,0507 |
| R + реальные данные H | 0,9555 | 0,0716 |
| R + синтетика в объёме H | 0,9538 | 0,0786 |
| R + 300 синтетических примеров | 0,9530 | 0,2001 |
| R + H + 300 синтетических примеров | 0,9596 | 0,2174 |
| Полный R | 0,9712 | 0,4775 |
| Полный R + вся принятая синтетика | 0,9699 | 0,5594 |

## Материалы и данные

[Архив исходных таблиц и пилота](https://drive.google.com/file/d/1hob2zzeKdkTNSeZA5WCQ0TzLKObkU0lu/view) · [Папка промежуточной сдачи](https://drive.google.com/drive/folders/1Jqkw4sQtOR8rJNyGxexAo2-O_xVQ8aFP) · [Снимки Label Studio](labeling/screenshots)

| Источник | Объём | Лицензия |
|---|---|---|
| [UCI SMS Spam Collection](https://doi.org/10.24432/C5CC84) | 5 574 сообщения, после очистки 5 171 | CC BY 4.0 |
| [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) | 5 095 фотографий Car, после фильтрации 4 658 | аннотации CC BY 4.0, выбранные фото CC BY 2.0 |
| [NUS SMS Corpus](https://doi.org/10.25540/WVM0-4RNX) и [SMS Phishing Dataset](https://doi.org/10.17632/f45bkkt8pr.1) | 40 и 110 SMS, в обучении 149 | CC BY 4.0 |
| [Wikimedia Commons](https://commons.wikimedia.org/) | 54 фотографии, в обучении 44 | пофайловые сведения в манифесте |

Независимый пилот в Label Studio охватывает 60 SMS и 30 кадров. Для 90 SMS и 24 кадров проверялась предразметка. Согласие рассчитано только по пилоту. В SMS использовано 3 879 новых сообщений и 1 292 лексические аугментации на фолд. Для Cars из 4 658 генераций SD-Turbo технический отбор прошла 4 091. Рамки предложены YOLO26n с готовыми весами. Для экспериментов модель создавалась из YAML со случайной инициализацией.

## Воспроизведение

Для чтения результатов достаточно файлов репозитория и ноутбуков 06 и 08. В каталоге work/december/training_from_scratch хранятся таблицы SMS и результаты запусков Cars. Итоговые метрики теста находятся в runs/fold*/heldout_metrics.json. Файлы results.csv содержат показатели обучения и валидации.

Базовое окружение — Python 3.12, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Pillow, psutil и Jupyter. Для обучения Cars применялись Python 3.11, PyTorch с CUDA и Ultralytics 8.4.230. Для FID и проекций необходим pytorch-fid. Label Studio устанавливается отдельно.

Распаковать архив исходных таблиц и пилота в корень репозитория с сохранением относительных путей. В каталоге data/raw используются sms и openimages, для исходных копий также поддерживаются uci и oi в скрипте подготовки. В data/interim хранятся манифесты, в data/processed/images_new_v1 — дополнительные фотографии, в data/annotations — сверенная разметка пилота. В labeling находятся конфигурации, задачи, выгрузки и результаты сверки.

```powershell
python -m pip install -r requirements.txt
$base = "work/december/training_from_scratch"
python src/data/prepare_training.py --out $base --dashboard-decisions "$base/dashboard_snapshot.json"
python src/synthetic/generate_sms_synthetic.py --prepared $base --out work/december/synthetic/sms_full
```

| Ноутбук | Предмет анализа |
|---|---|
| [01](notebooks/01_sms_eda.ipynb), [04](notebooks/04_cars_eda.ipynb) | Исходные данные и предварительные разбиения |
| [02](notebooks/02_sms_enrichment.ipynb), [05](notebooks/05_cars_enrichment.ipynb) | Состав реального пополнения и источники |
| [07](notebooks/07_annotation_agreement.ipynb) | Пилотная разметка и согласие |
| [03](notebooks/03_sms_training.ipynb) | Классификация, перплексия, опечатки, сходимость |
| [06](notebooks/06_cars_training.ipynb) | Проверка 35 запусков, повторное обучение по параметрам |
| [08](notebooks/08_results_summary.ipynb) | Сравнение, интервалы, проверка прогнозов и FID |

В 03 повторное обучение включается параметром RERUN, в 06 — RUN_TRAINING. Новые запуски сохраняются в work/reproduction. Для получения Open Images по идентификаторам используется src/data/materialize_cars.py. Для вариантов с синтетикой необходим каталог work/december/synthetic/cars_fold1/images с файлами из cars_candidates.csv. В репозитории есть манифест, отдельный архив этих фотографий в папке сдачи отсутствует.

Для пересчёта FID и проекций требуется набор yolo_full_fold1_S в work/december/training_from_scratch. Последовательность расчёта — src/reports/compute_fid.py, src/reports/embed_cars.py, src/reports/plot_tsne_cars.py. Графики и таблицы сохранены в reports. Методика первоначальной подготовки и передачи в [протоколе](docs/_archive/08_december_preparation.md) и [материалах передачи](docs/_archive/09_handoff.md) отражает состояние до обучения Cars.

Отчёт собирается из каталога report командой `tectonic main.tex` или двумя проходами XeLaTeX. Внешние рисунки находятся в reports/figures.
