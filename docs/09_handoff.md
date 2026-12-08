# Передача проекта frame203

## Материалы

- [Ветка annotation](https://github.com/Shadovv-Government/frame203/tree/annotation). Код, ноутбуки, конфигурации, codebook и скриншоты.
- [Рабочая папка передачи](https://drive.google.com/drive/folders/1UKOs-_oDAsluiZdJo-lLc1Xe1lhAHsb1). Декабрьские результаты, итоговая разметка, синтетика и первые шесть частей кэша Open Images.
- [ТЗ](https://docs.google.com/document/d/1uGC_u6EeHSucS9CLcQCyUrLGp9H_dhEJELAMj6r1v8o/edit) и [журнал](https://docs.google.com/spreadsheets/d/1wn3qrEvD4HWkhzXY1EhojdtxA9DBfmoZbLYiY-jBHgU/edit).
- [Протокол экспериментов](https://github.com/Shadovv-Government/frame203/blob/annotation/docs/08_december_preparation.md) и [кодбук v1.2](https://github.com/Shadovv-Government/frame203/blob/annotation/docs/03_codebook_v1.2.pdf).

| Файл в рабочей папке | Содержимое |
|---|---|
| [Исходные данные и пилот](https://drive.google.com/file/d/1hob2zzeKdkTNSeZA5WCQ0TzLKObkU0lu/view) | UCI, таблицы Open Images, манифесты, фото обогащения и независимый пилот |
| `01_frame203_data_and_results.zip` | Самостоятельный локальный архив исходных данных и декабрьских результатов с лекциями |
| `01b_frame203_december_results.zip` | Декабрьское дополнение для Google Диска. Распаковать после исходного архива |
| `02_frame203_label_studio.zip` | Пилот A/B, согласованный пилот, 24 проверенных кадра Cars, 90 проверенных SMS, шаблоны, JPEG и атрибуция |
| `03_openimages_photos_01.zip` … `03_openimages_photos_06.zip` | Доступная на Google Диске часть кэша. Полный кэш из 16 частей подготовлен локально. Недостающие фото скачиваются по индексам |
| `03_openimages_parts.json` | Контрольные суммы SHA-256 и количество снимков в каждой части |
| `ПЕРЕДАЧА.md` | Копия этой инструкции |

## 1. Восстановление

Клонировать ветку `annotation` или обновить её в имеющемся клоне командой `git pull --ff-only origin annotation`. Распаковать исходный архив и архив 01b в корень клона с сохранением путей. Архив 01 с локальной машины можно распаковать отдельно вместо этой пары. Затем распаковать доступные части 03 туда же. При сборке полного фолда `materialize_cars.py` скачивает недостающие JPEG по зафиксированному индексу. Начать можно с `--mode full --fold 1`, тогда в кэше окажутся все 4 658 изображений. Архив 02 предназначен для распаковки в отдельный каталог для Label Studio. Для получения контрольной суммы использовать `Get-FileHash -Algorithm SHA256 <файл>`.

```powershell
git clone --branch annotation https://github.com/Shadovv-Government/frame203.git
cd frame203
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
py -3.12 -m venv work/december/yolo_cuda
work/december/yolo_cuda/Scripts/python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
work/december/yolo_cuda/Scripts/python.exe -m pip install ultralytics==8.4.230
work/december/yolo_cuda/Scripts/python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Сборка CUDA проверена на Windows с RTX 4060. Для другой платформы выбрать подходящую сборку PyTorch. Проверенные версии пакетов приведены в `work/december/requirements-*.txt` из архива 01b. Короткий путь к клону упрощает запуск на Windows.

## 2. Состояние

| Часть | Состояние |
|---|---|
| SMS | 5 171 исходное сообщение после очистки, 149 реальных дополнений, по 5 171 синтетическому SMS на фолд. 35 запусков завершены. Таблицы, интервалы, графики, перплексия и t-SNE сохранены в ноутбуке 03 |
| Реальное пополнение Cars | 54 кадра и 443 рамки с учётом пилота. Для обучения отобраны 44 кадра и 337 отдельных рамок. Полная разметка, включая десять кадров с `group_of`, в архиве 02 |
| Исходные Cars | 4 658 изображений и пять фолдов. Подготовлены индексы для полного исходного, малого исходного и малого с реальным пополнением |
| Синтетика Cars | Пробная партия из 48 кадров. Принятая партия для итогового обучения пока отсутствует |
| Обучение Cars | Контрольная эпоха на GPU пройдена. Сравнительные прогоны, анализ и FID предстоят |

`work/december/reviewed/` содержит проверенные решения. `labeling/exports/pilot/` содержит независимую разметку A/B. Метрики согласия относятся к пилоту. В `work/december/training_from_scratch/` находятся проверенные индексы, размеры выборок и метрики. Абсолютные пути `dataset.yaml` создаются на машине запуска по этим индексам.

## 3. Синтетика Cars

1. В Colab загрузить `work/december/synthetic/FRAME203_Synthetic_Colab.ipynb` и поместить `frame203_synthetic_colab.zip` в корень своего Диска. Включить GPU, указать `TARGET="cars"`, `FOLD=1`, `ATTEMPTS=50`. Блокнот сохраняет JPEG и `cars_candidates.csv` после каждой попытки. Для продолжения увеличить общее число попыток с тем же каталогом. Локальная команда с Diffusers, Accelerate и Ultralytics — `python src/generate_colab.py --target cars --fold 1 --attempts 50 --out work/december/synthetic`.
2. Проверить сцены и рамки, включая пропущенные Car, лишние подклассы и неразделимые группы. Для принятых кадров поставить `accepted=1`, при необходимости исправить `boxes_json`. Формат рамок — `[[x_min,y_min,x_max,y_max], ...]` в долях кадра. JPEG лежат рядом с CSV по указанным в нём путям. Проверить точные и близкие дубли, записать объём и причины отбраковки.
3. Сначала принять хотя бы **44** кадра для контроля равного объёма. Для малого сравнения ниже задано 100 кадров. Объём закрепляется до просмотра метрик. Для полного S цель — **4 658 принятых кадров**. Аугментаций до 25%, исходники только из `train` своего фолда. Общий манифест можно использовать в пяти фолдах с `--shared-generated`, если он содержит только генерации с нуля с пустым `parent_id`. Для аугментаций подготовить манифест с привязкой к фолдам и запускать сборку без `--shared-generated`.
4. В генераторе YOLO предлагает рамки. В сравнительном эксперименте YOLO26n стартует с нуля из `yolo26n.yaml` с `pretrained=False`. Веса [прошлой лабораторной](https://github.com/kiruganich/comp_vision/blob/main/LR3.ipynb) пригодны только как дополнительный детектор при проверке предложений.

## 4. Обучение Cars

Запуск из корня проекта после распаковки. `$syn` указывает на проверенный CSV. Готовые выборки переиспользуются в пределах одной версии манифеста. При изменении данных создавать новые каталоги выборок и результатов.

```powershell
$py = ".venv/Scripts/python.exe"
$gpu = "work/december/yolo_cuda/Scripts/python.exe"
$base = "work/december/training_from_scratch"
$cache = "work/december/training/cars_openimages_cache"
$syn = "work/december/synthetic/cars_fold1/cars_candidates.csv"
$variants = @(
    @{ Mode="small"; Suffix="";      Name="small_R";      Extra=@() },
    @{ Mode="small"; Suffix="_H";    Name="small_R_H";    Extra=@("--add-real") },
    @{ Mode="small"; Suffix="_S";    Name="small_R_S";    Extra=@("--synthetic",$syn,"--shared-generated","--synthetic-count","100") },
    @{ Mode="small"; Suffix="_H_S";  Name="small_R_H_S";  Extra=@("--add-real","--synthetic",$syn,"--shared-generated","--synthetic-count","100") },
    @{ Mode="small"; Suffix="_S_eq"; Name="small_R_S_eq"; Extra=@("--synthetic",$syn,"--shared-generated","--reference-count") },
    @{ Mode="full";  Suffix="";      Name="full_R";       Extra=@() },
    @{ Mode="full";  Suffix="_S";    Name="full_R_S";     Extra=@("--synthetic",$syn,"--shared-generated") }
)
foreach ($fold in 1..5) {
    foreach ($v in $variants) {
        $mode = $v.Mode
        $dataset = "$base/yolo_${mode}_fold${fold}$($v.Suffix)/dataset.yaml"
        if (!(Test-Path -LiteralPath $dataset)) {
            $extra = $v.Extra
            & $py src/materialize_cars.py --prepared $base --cache $cache --mode $mode --fold $fold @extra
            if ($LASTEXITCODE -ne 0) { throw "Сборка $($v.Name), фолд $fold" }
        }
        if (!(Test-Path "$base/runs/fold${fold}_$($v.Name)/heldout_metrics.json")) {
            & $gpu src/run_cars_experiment.py --data $dataset --fold $fold --variant $v.Name --project "$base/runs" --device 0
            if ($LASTEXITCODE -ne 0) { throw "Обучение $($v.Name), фолд $fold" }
        }
    }
}
```

До приёмки синтетики оставить в `$variants` только `small_R`, `small_R_H` и `full_R`. Размеры и состав val/test перечислены в `cars_readiness.json`. После прерывания перенести каталог незавершённого запуска в отдельное место и повторить вариант. Для полного сравнения проверить фактический объём S по каждому фолду.

Из `results.csv` и `heldout_metrics.json` собрать mAP50/mAP50–95, среднее, разброс, интервалы, кривые, устойчивость к размытию, время и память. Для синтетики добавить FID и сравнение распределений. Для сравнения использовать [ноутбук Cars](https://github.com/Shadovv-Government/frame203/blob/annotation/notebooks/06_cars_training.ipynb) и структуру готового [ноутбука SMS](https://github.com/Shadovv-Government/frame203/blob/annotation/notebooks/03_sms_training.ipynb).

## 5. Сдача

- Импортировать проверенные и пилотные JSON в SciBox Label Studio по протоколу. Проверить фото и атрибуты рамок, сохранить ссылку, скриншоты и повторный экспорт.
- Внести фактическое время ручной проверки, число принятых синтетических примеров и метрики Cars в журнал.
- Собрать отчёт по ТЗ. Включить данные до и после обогащения, сравнение моделей, затраты, ограничения, скриншоты и протокол использования языковых моделей.
