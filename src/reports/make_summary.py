import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import json, math, re, statistics as st, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'work' / 'december' / 'training_from_scratch'
RUNS = BASE / 'runs'
SMS = BASE / 'sms_experiments.csv'
OUT = ROOT / 'СВОДКА_РЕЗУЛЬТАТОВ.md'
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
CV = ['small_R', 'small_R_H', 'small_R_S', 'small_R_H_S', 'small_R_S_eq', 'full_R', 'full_R_S']
SV = ['small_R', 'small_R+H', 'small_R+S', 'small_R+H+S', 'small_R+S_eq', 'full_R', 'full_R+S']


def ms(v):
    n = len(v)
    m = sum(v) / n
    s = st.stdev(v) if n > 1 else 0.0
    h = T975.get(n - 1, 2.776) * s / math.sqrt(n) if n > 1 else 0.0
    return m, s, m - h, m + h


def lvl_map(x):
    for t, w in [(0.1, 'очень низкое'), (0.3, 'низкое'), (0.5, 'среднее'), (0.7, 'хорошее'), (0.9, 'высокое')]:
        if x < t:
            return w
    return 'очень высокое'


def lvl_f1(x):
    for t, w in [(0.7, 'слабое'), (0.85, 'среднее'), (0.93, 'хорошее'), (0.97, 'высокое')]:
        if x < t:
            return w
    return 'очень высокое'


def lvl_std(x, base):
    r = x / base if base else 0
    return 'малый разброс' if r < 0.05 else ('умеренный разброс' if r < 0.15 else ('заметный разброс' if r < 0.4 else 'очень большой разброс'))


def f(x, d=3):
    return ('%.' + str(d) + 'f') % x


cars = {v: {} for v in CV}
for v in CV:
    for k in range(1, 6):
        p = RUNS / f'fold{k}_{v}' / 'heldout_metrics.json'
        if p.exists():
            cars[v][k] = json.loads(p.read_text(encoding='utf-8'))

sms = {v: {} for v in SV}
with open(SMS, encoding='utf-8') as fh:
    for r in csv.DictReader(fh):
        if r['variant'] in sms:
            sms[r['variant']][int(r['fold'])] = {k: float(r[k]) for k in ['macro_f1', 'noisy_macro_f1', 'macro_f1_drop', 'spam_recall', 'train_seconds', 'peak_rss_mib']}

L = []
A = L.append
A('# Сводка результатов экспериментов Frame203')
A('')
A('Файл создан скриптом `src/reports/make_summary.py` из `runs/fold*/heldout_metrics.json` и `sms_experiments.csv`. Скрипт ничего не обучает. Среднее и стандартное отклонение считаются по фолдам, доверительный интервал 95% — по t-распределению Стьюдента (n фолдов − 1 степеней свободы).')
A('')
A('## 1. Cars (YOLO26n с нуля, 1 класс Car)')
A('')
A('| Вариант | Фолдов | mAP50 (среднее ± std) | 95% ДИ mAP50 | mAP50–95 | mAP50 с размытием | Падение mAP50–95 | Эпох (мин.) | Время, мин | Пик VRAM, ГБ |')
A('|---|---|---|---|---|---|---|---|---|---|')
for v in CV:
    d = cars[v]
    if not d:
        continue
    g = lambda key: [d[k][key] for k in sorted(d)]
    a = ms(g('mAP50')); b = ms(g('mAP50_95')); c = ms(g('blurred_mAP50')); e = ms(g('mAP50_95_drop'))
    ep = min(g('completed_epochs')); tm = sum(g('train_seconds')) / len(d) / 60
    vr = max(g('peak_vram_bytes')) / 1e9
    A(f'| {v} | {len(d)} | {f(a[0])} ± {f(a[1])} | {f(a[2])}…{f(a[3])} | {f(b[0],4)} ± {f(b[1],4)} | {f(c[0])} | {f(e[0],4)} | {int(ep)} | {tm:.1f} | {vr:.2f} |')
A('')
A('### mAP50 по фолдам')
A('')
A('| Вариант | ' + ' | '.join(f'Фолд {k}' for k in range(1, 6)) + ' |')
A('|---|' + '---|' * 5)
for v in CV:
    A(f'| {v} | ' + ' | '.join(f(cars[v][k]['mAP50']) if k in cars[v] else '—' for k in range(1, 6)) + ' |')
A('')
A('### Парные разности по фолдам (mAP50)')
A('')
A('| Сравнение | Среднее Δ | Мин…макс Δ | Фолдов с приростом |')
A('|---|---|---|---|')
for x, y in [('full_R_S', 'full_R'), ('small_R_S', 'small_R'), ('small_R_H', 'small_R'), ('small_R_H_S', 'small_R'), ('small_R_H_S', 'small_R_H'), ('small_R_S', 'small_R_S_eq'), ('small_R_H', 'small_R_S_eq')]:
    ks = sorted(set(cars[x]) & set(cars[y]))
    dl = [cars[x][k]['mAP50'] - cars[y][k]['mAP50'] for k in ks]
    if dl:
        A(f'| {x} − {y} | {dl and sum(dl)/len(dl):+.3f} | {min(dl):+.3f}…{max(dl):+.3f} | {sum(1 for t in dl if t > 0)} из {len(dl)} |')
short = [(v, k) for v in CV for k in cars[v] if cars[v][k]['completed_epochs'] < 30]
A('')
if short:
    A('Прогоны, завершившиеся раньше 30 эпох (сработал ранний останов, patience=10): ' + ', '.join(f'fold{k}_{v} ({int(cars[v][k]["completed_epochs"])} эпох, mAP50 {f(cars[v][k]["mAP50"])})' for v, k in short) + '.')
    for v in sorted({v for v, _ in short}):
        ks = [k for k in cars[v] if cars[v][k]['completed_epochs'] >= 30]
        a = ms([cars[v][k]['mAP50'] for k in ks])
        A(f'Среднее mAP50 {v} без этих прогонов ({len(ks)} фолда): {f(a[0])}.')
A('')
A('## 2. SMS (TF-IDF + логистическая регрессия, спам/не спам)')
A('')
A('| Вариант | Фолдов | macro-F1 (среднее ± std) | 95% ДИ | Recall спама | macro-F1 с опечатками | Падение macro-F1 | Время обучения, с | Пик RSS, МиБ |')
A('|---|---|---|---|---|---|---|---|---|')
for v in SV:
    d = sms[v]
    if not d:
        continue
    g = lambda key: [d[k][key] for k in sorted(d)]
    a = ms(g('macro_f1')); b = ms(g('spam_recall')); c = ms(g('noisy_macro_f1')); e = ms(g('macro_f1_drop'))
    A(f'| {v} | {len(d)} | {f(a[0],4)} ± {f(a[1],4)} | {f(a[2],4)}…{f(a[3],4)} | {f(b[0],3)} | {f(c[0],4)} | {e[0]:+.4f} | {sum(g("train_seconds"))/len(d):.2f} | {max(g("peak_rss_mib")):.0f} |')
A('')
A('### Парные разности по фолдам (macro-F1)')
A('')
A('| Сравнение | Среднее Δ, п.п. | Мин…макс Δ, п.п. | Фолдов с приростом |')
A('|---|---|---|---|')
for x, y in [('full_R+S', 'full_R'), ('small_R+S', 'small_R'), ('small_R+H', 'small_R'), ('small_R+H+S', 'small_R'), ('small_R+S', 'small_R+S_eq')]:
    ks = sorted(set(sms[x]) & set(sms[y]))
    dl = [100 * (sms[x][k]['macro_f1'] - sms[y][k]['macro_f1']) for k in ks]
    if dl:
        A(f'| {x} − {y} | {sum(dl)/len(dl):+.2f} | {min(dl):+.2f}…{max(dl):+.2f} | {sum(1 for t in dl if t > 0)} из {len(dl)} |')
A('')
A('## 3. Что измерялось')
A('')
A('- mAP50 (Cars): средняя точность детекции при пороге пересечения рамок IoU ≥ 0,5. Показывает, как часто модель находит машину и ставит рамку примерно там, где разметка.')
A('- mAP50–95 (Cars): среднее mAP по порогам IoU от 0,5 до 0,95 с шагом 0,05. Строже, учитывает точность положения рамки.')
A('- mAP50 с размытием (Cars): та же метрика на тестовых кадрах после одинакового гауссова размытия (радиус 0,4% размера кадра). Проверка устойчивости к искажению.')
A('- Падение mAP50–95 (Cars): mAP50–95 на чистых кадрах минус на размытых; чем меньше, тем устойчивее.')
A('- macro-F1 (SMS): среднее F1 по двум классам (ham и spam) без учёта их доли. Важна, потому что спама мало (около 13%).')
A('- Recall спама (SMS): доля настоящего спама, которую модель нашла.')
A('- macro-F1 с опечатками (SMS): macro-F1 на тестовых текстах с одинаково внесёнными опечатками; падение — разница с чистым тестом, отрицательное значение значит рост.')
A('- Std по фолдам: разброс метрики между 5 разбиениями, мера стабильности. 95% ДИ — интервал, в котором лежит истинное среднее при 5 наблюдениях; при n=5 он широкий.')
A('- Время обучения, пик VRAM / RSS: вычислительные затраты на прогон.')
A('')
A('## 4. Как читать значения (диапазоны)')
A('')
A('Границы условные, это ориентир для текста отчёта, а не стандарт.')
A('')
A('| mAP50 / mAP50–95 | Смысл |')
A('|---|---|')
A('| < 0,10 | модель почти ничего не находит |')
A('| 0,10–0,30 | низкое качество, находит часть объектов, много пропусков |')
A('| 0,30–0,50 | среднее, пригодно только для грубой оценки |')
A('| 0,50–0,70 | хорошее качество |')
A('| 0,70–0,90 | высокое качество |')
A('| > 0,90 | очень высокое, для детекции с нуля бывает редко |')
A('')
A('| macro-F1 / recall | Смысл |')
A('|---|---|')
A('| < 0,70 | слабое, классификатор путает классы |')
A('| 0,70–0,85 | среднее |')
A('| 0,85–0,93 | хорошее |')
A('| 0,93–0,97 | высокое |')
A('| > 0,97 | очень высокое, остаток ошибок мал, различия между вариантами трудно отличить от шума |')
A('')
A('| Std / среднее | Смысл |')
A('|---|---|')
A('| < 5% | малый разброс, результат стабилен |')
A('| 5–15% | умеренный |')
A('| 15–40% | заметный, выводы по отдельным фолдам ненадёжны |')
A('| > 40% | очень большой, результат зависит от разбиения |')
A('')
A('Падение при искажении: меньше 0,01 — практически нет деградации; 0,01–0,03 — умеренная; больше 0,03 — сильная. Прирост от обогащения считается заметным, когда он положителен на всех фолдах и 95% ДИ разности не включает 0.')
A('')
A('## 5. Что означают полученные значения')
A('')
A('| Набор | Вариант | Среднее | Уровень | Разброс |')
A('|---|---|---|---|---|')
for v in CV:
    d = cars[v]
    if d:
        a = ms([d[k]['mAP50'] for k in d])
        A(f'| Cars, mAP50 | {v} | {f(a[0])} | {lvl_map(a[0])} | {lvl_std(a[1], a[0])} (std {f(a[1])}) |')
for v in SV:
    d = sms[v]
    if d:
        a = ms([d[k]['macro_f1'] for k in d])
        A(f'| SMS, macro-F1 | {v} | {f(a[0],4)} | {lvl_f1(a[0])} | {lvl_std(a[1], a[0])} (std {f(a[1],4)}) |')
A('')
A('## 6. Ограничения')
A('')
A('- Фолдов всего 5, поэтому доверительные интервалы широкие, а парные тесты слабые; о значимости можно говорить осторожно.')
A('- Рамки синтетических кадров Cars предварительно ставил `yolo26n.pt`; его происхождение (предобучен ли он) не проверено, возможен перенос знаний.')
A('- Синтетика SMS построена по 81 сценарию-шаблону, независимой ручной проверки не было (`independent_manual_review: not_performed`). На шаблонной синтетике возможна завышенная оценка.')
A('- Одно значение размытия и один набор опечаток; устойчивость проверена в одной точке.')
A('- Seed различается между фолдами (43, 44, …), внутри фолда одинаков для всех вариантов.')
A('- Скорость отдельных эпох зависела от загрузки системы; на метрики это не влияет, но времена в таблице (особенно fold1_full_R_S) ими искажены.')
OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
print('ok', OUT, len(L))
