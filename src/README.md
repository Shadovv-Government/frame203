# Программы исследования

Все команды выполняются из корня проекта. [Состав входных файлов](../docs/ARTIFACTS.md) · [Реестр](../docs/experiment_registry.csv)

## Сохранённые результаты

Для анализа использовался Python 3.12. Для детектора использовались Python 3.11, PyTorch 2.11.0 с CUDA 12.8, torchvision 0.26.0 и Ultralytics 8.4.230 в отдельном окружении. Для пересчёта по готовым таблицам установка CUDA не требуется.

```powershell
python -m pip install -r requirements.txt
python src/training/run_sms_experiments.py --help
python src/training/run_cars_experiment.py --help
python -m jupyterlab
```

Перечисленные ниже программы обновляют соответствующие расчётные таблицы и рисунки. Для сопоставления с исходными результатами следует работать в отдельной копии проекта.

| Программа | Вход | Результат |
|---|---|---|
| [build_artifact_registry.py](reports/build_artifact_registry.py) | Журналы, состав разбиений и доступные веса | Реестр 70 запусков и контрольные суммы. При отсутствии весов сохраняются ранее записанные хеши |
| [enrichment_stats.py](reports/enrichment_stats.py) | Файлы SMS, манифест Cars и исходная разметка Open Images | Состав H и S, размеры рамок, сцены и группы |
| [verify_cars_archive.py](reports/verify_cars_archive.py) | ZIP синтетических кадров или общий архив входных данных | Число проверенных JPEG, уникальных SHA-256 и принятых рамок |
| [check_features.py](reports/check_features.py) | Сохранённый NPZ | Контроль FID и сравнение идентификаторов |
| [compare_cars.py](inference/compare_cars.py) | Тест первого разбиения и две лучшие модели | Повторная оценка, прогнозы, ошибки по размеру и плотности объектов |
| [group_overlap.py](inference/group_overlap.py) | Прогнозы двух моделей и исходные групповые рамки | Пересечения ложных предсказаний с исключёнными группами |
| [cars_diagnostics.py](reports/cars_diagnostics.py) | Таблицы и архив изображений | Графики геометрии, полноты и примеры отбора |

После распаковки локальных архивов в копию проекта и при расположении исходного ZIP на уровень выше корня доступны команды без обучения.

```powershell
python src/reports/build_artifact_registry.py
python src/reports/make_summary.py
python src/reports/verify_cars_archive.py ../frame203-inputs.zip
python src/reports/enrichment_stats.py
python src/reports/check_features.py
python src/inference/group_overlap.py
python src/reports/cars_diagnostics.py --archive ../frame203-inputs.zip
```

Отдельная проверка двух сохранённых моделей в окружении детектора читает 1 125 тестовых кадров. Эталонные рамки восстанавливаются по ImageID. После выполнения можно повторить расчёт пересечений и построение графиков.

```powershell
python src/inference/compare_cars.py --photos work/december/training_from_scratch/yolo_full_fold1/images/test --device 0
```

Программа `make_summary.py` сверяет таблицы README и сводки с исходными метриками. Флаг `--write` обновляет числовые строки. Текст выводов проверяется отдельно.

## Обучение

[Разбиения](data/prepare_training.py) формируются по шаблонам SMS и авторам фотографий. Состав реального теста фиксируется внутри каждого фолда. [Классификатор](training/run_sms_experiments.py#L160-L166) обучает TF-IDF и логистическую регрессию заново. [Детектор](training/run_cars_experiment.py#L68-L95) создаётся из YAML. Веса предыдущих запусков не передаются.

Следующие команды описывают новые эксперименты. Защитный флаг обязателен. Для анализа имеющихся результатов эти команды не нужны. Первый пример охватывает все варианты SMS. Второй показывает полный R + S первого разбиения Cars и требует исходные фотографии или доступ к их источнику.

```powershell
$base = "work/december/training_from_scratch"
python src/training/run_sms_experiments.py --allow-training --prepared $base --synthetic work/december/synthetic/sms_full/sms_synthetic.csv --small-synthetic 300 --expected-full-synthetic 5171 --diagnostics --out work/reproduction/sms
python src/data/materialize_cars.py --prepared $base --mode full --fold 1 --out work/reproduction/yolo_full_fold1_S --synthetic work/december/synthetic/cars_fold1/cars_candidates.csv --shared-generated
python src/training/run_cars_experiment.py --allow-training --data work/reproduction/yolo_full_fold1_S/dataset.yaml --variant full_R_S --fold 1 --device 0 --project work/reproduction/runs
```

[Сбор и сверка](labeling) · [Подготовка выборок](data) · [Синтез](synthetic) · [Обучение](training) · [Оценка](inference) · [Отчётные расчёты](reports)
