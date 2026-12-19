# Артефакты проекта: где лежат и как проверить

Состояние на 18.12.2026. Все файлы относятся к уже выполненным экспериментам. Ничего из перечисленного не пересоздавалось и не переобучалось.

## Реестр

| Артефакт | Где лежит | Хранение | Проверка |
|---|---|---|---|
| Метрики теста Cars (35 запусков) | `work/december/training_from_scratch/runs/fold*_*/heldout_metrics.json` | Git | `docs/experiment_registry.csv` собран из них скриптом `src/reports/build_artifact_registry.py` |
| Журналы обучения Cars | `.../runs/fold*_*/results.csv`, `args.yaml` | Git | число строк `results.csv` равно `completed_epochs` (проверяет ноутбук 06) |
| Метрики SMS (35 запусков) | `work/december/training_from_scratch/sms_experiments.csv` | Git | ноутбук 08 пересчитывает F1 из `sms_oof_predictions.csv` |
| Прогнозы SMS по фолдам | `.../sms_oof_predictions.csv` | Git | совпадение с `sms_experiments.csv` (ячейка проверки в ноутбуке 08) |
| Веса YOLO `best.pt`, `last.pt` (по 35) | `work/december/training_from_scratch/runs/fold*_*/weights/` | только компьютер автора, в Git и на Диске нет | SHA-256 в `docs/artifacts_sha256.csv` (71 строка) |
| Копия весов | папка `КУРСАЧ ФРЕЙМ_artifacts_backup/yolo_runs/` рядом с проектом | только компьютер автора | хеши копий сверены с оригиналами при копировании |
| Детектор для предразметки | `work/december/weights/yolo26n.pt` | только компьютер автора | SHA-256 в `docs/artifacts_sha256.csv` |
| SMS-пайплайн (TF-IDF + логистическая регрессия) | не найден | нигде | эксперимент не сохранял обученные пайплайны. Проверено: код, проект, `work/december`, Google Диск |
| Эмбеддинги Inception, fold 1 | `reports/tables/cars_inception_embeddings_fold1.npz` (38,9 МБ) | только компьютер автора, не в коммите | создаёт `src/reports/embed_cars.py`, график строит `src/reports/plot_tsne_cars.py` |
| Манифест синтетики Cars | `work/december/synthetic/cars_fold1/cars_candidates.csv` | Git | 4 658 строк, 4 091 принято, модель `stabilityai/sd-turbo`, 60 запросов |
| Изображения синтетики Cars | `work/december/synthetic/cars_fold1/images` | не проверялось в Git; на Диске в папке передачи не найдены | нужны для повторного обучения вариантов с S |
| Синтетика SMS | `work/december/synthetic/sms_full/sms_synthetic.csv` (5,9 МБ) | только компьютер автора | нужна ноутбуку 03; в Git отсутствует |
| Colab-ноутбук синтетики | `work/december/synthetic/FRAME203_Synthetic_Colab.ipynb` и `frame203_synthetic_colab.zip` | только компьютер автора | поиск токенов и ключей совпадений не дал; в репозиторий не включён |
| Фото Open Images | `work/december/training/cars_openimages_cache` (4 658 файлов) | только компьютер автора, восстанавливаются `src/data/materialize_cars.py` | архивы фото на Google Диске в папке передачи |
| Архив результатов, Label Studio | Google Диск, папка «frame203 — передача Григорию — 08.12.2026» | Диск | `01b_frame203_december_results.zip`, `02_frame203_label_studio.zip`, `03_openimages_photos_01…06.zip` |
| Журнал работ и источники | Google Таблица (ссылка в README), листы «Журнал» и «Источники» | Диск | 45 и 19 строк |

## Как проверить веса

```powershell
python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" work/december/training_from_scratch/runs/fold1_full_R_S/weights/best.pt
```

Сравнить со столбцом `best_sha256` в `docs/experiment_registry.csv`. Либо в ноутбуке 06 включить `VERIFY_HASHES = True`.

## Повторная оценка сохранённых весов

`src/inference/predict_cars_examples.py --run fold1_full_R_S --verify` загружает `best.pt` и оценивает его на неизменном тесте без обучения. Результат 18.12.2026 для `fold1_full_R_S`: mAP50 и mAP50–95 совпали с `heldout_metrics.json` с точностью до последнего знака (0,7231 и 0,5597, разница 0,0). Это отдельный расчёт, исторические метрики он не заменяет.

## Чего нет и что это значит

- Предсказание SMS на новом сообщении исторической моделью невозможно, пайплайн не сохранялся. Новая модель не заменяет историческую.
- Для остальных 34 запусков Cars веса сохранены, но примеры предсказаний построены только для одного.
