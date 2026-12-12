# Инструкция: от новых записей до готовых билдов

Полный порядок действий, когда придут записи P05 и P06: проверка, сравнение
признаков, финальная модель, проверка вживую, перенос на Windows, билды для
Windows и Linux, цифры для презентации. Все команды запускаются из корня
репозитория (папка, где лежит `config.yaml`).

Время: в целом около 2 часов, из них примерно час просто ждёшь, пока
обучаются модели (шаг 3).

---

## 0. Подготовка (Linux)

```bash
cd ~/Documents/Petuhon_pr/CV_gamepad
git pull                      # если что-то правил на другой машине
uv sync --group train         # пакеты + TensorFlow для обучения
uv run pytest -q              # должно быть "56 passed" (или больше), ни одного failed
```

Если `pytest` что-то завалил, дальше не иди: значит, код сломан, и любые цифры
будут враньём.

---

## 1. Забрать записи

Телеграм складывает файлы сюда:

```
~/.var/app/org.telegram.desktop/data/TelegramDesktop/tdata/temp_data/
```

Перенеси zip-архивы участников в папку записей:

```bash
mv ~/.var/app/org.telegram.desktop/data/TelegramDesktop/tdata/temp_data/P05_*.zip data/recordings/
mv ~/.var/app/org.telegram.desktop/data/TelegramDesktop/tdata/temp_data/P06_*.zip data/recordings/
ls data/recordings/
```

**Если два человека записались под одним ID** (например, оба `P05`), у
второго файл будет называться `P05_S01_normal (1).zip`. Скрипт такой архив
специально пропустит, чтобы не затереть первого. Чини руками так:

```bash
cd data/recordings
mkdir fix && cd fix
unzip "../P05_S01_normal (1).zip"           # появится P05/S01_normal/
mkdir -p ../P06
mv P05/S01_normal ../P06/S01_normal          # переносим к правильному ID
sed -i 's/^participant: P05$/participant: P06/' ../P06/S01_normal/meta.yaml
cd .. && rm -r fix && mv "P05_S01_normal (1).zip" ~/                 # архив убираем из папки
cd ../..
```

(Если у второго человека несколько сессий, повтори это для каждой. Номера
сессий у нового ID должны идти S01, S02... и не повторяться.)

---

## 2. Проверить записи

```bash
uv run python scripts/check_recordings.py
```

Скрипт сам распакует новые zip-архивы и выведет по строке на каждую сессию.
Как читать колонки:

| Колонка | Хорошо | Плохо, что значит |
|---|---|---|
| `status` | `OK` или `WARN` | `BAD`: файлы битые, сессию не использовать |
| `protocol` | `5` у P05/P06 | `4`: человек скачал старую версию с GitHub, перевёрнутой руки с согнутыми пальцами в записи нет |
| `minutes` | около 6.5 | меньше 2 и в предупреждениях `aborted`: запись прервана. Прерванные `train.py` сам пропускает |
| `press_agree` | 0.8 и выше | ниже 0.7: перепутаны руки, опаздывал за полоской или плохо откалибровался |
| `rest_false` | меньше 0.05 | больше: в покое пальцы были полусогнуты |
| `flip_agree` | 0.9 и выше | ниже 0.7: руку переворачивал не до конца (как P03) |
| `flip_press_agree` | **новая колонка**, есть только у протокола 5. Чем выше, тем лучше; 0.5 и выше нормально | очень низко: скорее всего, человек поворачивал руку обратно, прежде чем согнуть палец |

Предупреждение `low FPS 18` — норма для ноутбучных камер, не страшно.

Полную таблицу можно сохранить для отчёта:

```bash
uv run python scripts/check_recordings.py --csv data/results/recordings_check.csv
```

---

## 3. Сравнить наборы признаков (главный эксперимент)

Есть три набора признаков для модели (подробно в `src/gamepad/dataset.py`):

| Набор | Что внутри | Зачем |
|---|---|---|
| `camera_facing` | точки руки в осях камеры + сгибы + сторона ладони | самые первые модели; из-за `facing` пальцы умирали при перевёрнутой руке |
| `camera` | то же, но **без** стороны ладони | проверяем, хватит ли одного протокола v5 |
| `palm` | точки, повёрнутые в оси самой ладони, + сгибы | перевёрнутая рука выглядит как обычная; на 4 людях было чуть хуже на обычной руке |

Запуск всего сравнения одной командой (каждый человек по очереди становится
тестом, 3 seed):

```bash
uv run --group train python scripts/compare_features.py
```

Это 3 набора × 6 человек × 3 seed = 54 обучения, **около часа**. Можно
оставить работать. Если времени мало, сначала быстрый вариант (~15-20 мин):

```bash
uv run --group train python scripts/compare_features.py --model mlp --seeds 0 1
```

`models/` эти прогоны **не трогают** (флаг `--no-save` внутри), так что
сломать живую модель так нельзя.

В конце будет таблица такого вида:

```
features       model   runs         F1    flip F1  false/min     missed
-              rule       6       0.72          -       3.70         6%
palm           mlp       18       ...
camera         mlp       18       ...
camera_facing  mlp       18       ...
...
```

И файлы `data/results/compare_features_<время>.csv` (каждый прогон) и `.md`
(итоговая таблица, её можно прямо вставлять в отчёт и на слайд).

### Как выбрать

Смотри на строки **`mlp`** (она работает в живой программе):

- `flip F1` считается только на людях с протоколом 5 (P05, P06). Это ответ на
  вопрос «работают ли пальцы при перевёрнутой руке».
- `false/min` (ложных нажатий в минуту) — главная игровая метрика.

Правило:
1. Если у какого-то набора `flip F1` заметно выше остальных (на 0.1 и больше),
   а `false/min` хуже лучшего не больше чем на 0.5, бери его.
2. Иначе бери набор с самым маленьким `false/min`.
3. `camera_facing` брать только если он вдруг выиграл по обоим пунктам: он
   «старый», его проблема как раз в перевёрнутой руке.

Ожидание по 4 людям: `camera` по `false/min` лучше `palm`. Что покажет
`flip F1`, неизвестно, ради этого и эксперимент.

Запиши выбранный набор в `config.yaml`:

```yaml
recognition:
  model: mlp
  features: camera        # <- сюда победителя: palm, camera или camera_facing
```

**Про 1D-CNN:** если она снова скачет между seed (F1 то 0.8, то 0.3), это
тоже результат: «на 6 людях временная модель нестабильна». В живую программу
её всё равно не ставим (там только `rule` и `mlp`).

---

## 4. Финальная модель

Обучается на **всех** людях, тестовых данных у неё нет (её качество — то, что
намерил шаг 3):

```bash
uv run --group train python scripts/train.py --final --model mlp cnn1d
```

В конце должно быть `Final models trained on N sessions: ...`, где N — все
нормальные сессии (без прерванных). Модели легли в `models/mlp.npz` и
`models/cnn1d.npz`.

Проверь, что в файл записался правильный набор признаков:

```bash
uv run python -c "from gamepad.models.mlp import MLPModel; m = MLPModel('models/mlp.npz'); print(m.features, m.info['trained'])"
```

---

## 5. Проверить вживую на Linux

```bash
uv run python scripts/run.py --model mlp --output console
```

В терминале при старте будет строка `MLP trained ... on N sessions, <набор> features`.

Что проверить (по 10-20 секунд каждое):
1. Руки ладонями к камере, расслаблены, подержать 3 секунды: появятся кольца стиков.
2. Каждый палец по очереди: загорается своя кнопка, при разгибании гаснет.
3. **Главное:** перевернуть правую руку тыльной стороной (горит `RT`) и
   согнуть указательный: должна загореться `A` вместе с `RT`. То же левой
   (`LT` + D-pad).
4. Просто посидеть 30 секунд с расслабленными руками: ложных нажатий быть не должно.

`q` — выход. Если пункт 3 не работает, но шаг 3 показал хороший `flip F1`,
напиши в отчёте и это: офлайн-метрика и живое ощущение могут расходиться.

---

## 6. Перенести модель на Windows

Модели не лежат в git (`models/` в `.gitignore`), поэтому их надо скопировать
руками. Проще всего прямо из Linux на диск Windows:

```bash
udisksctl mount -b /dev/nvme1n1p2                  # диск D: Windows; покажет, куда смонтирован
find /run/media/$USER -maxdepth 4 -name config.yaml # найти папку проекта на D: (у диска нет имени, папка будет с длинным кодом)
cp models/mlp.npz models/cnn1d.npz "/run/media/$USER/<диск>/<путь к проекту>/models/"
udisksctl unmount -b /dev/nvme1n1p2
```

(Если `udisksctl mount` скажет, что диск только для чтения, Windows не
выключилась до конца: загрузись в Windows, выключи её через «Завершение
работы» с зажатым Shift и попробуй снова. Запасной вариант: скинуть
`mlp.npz` себе в Телеграм и скачать на Windows.)

---

## 7. Windows: проверка и игра

В PowerShell, в папке проекта:

```powershell
git pull
uv sync
uv run python scripts/download_model.py       # если models\hand_landmarker.task ещё нет
uv run python scripts/run.py --model mlp --output vgamepad
```

Те же проверки, что в шаге 5, плюс:
- `joy.cpl` (Win+R → `joy.cpl`): там должен появиться Xbox 360 Controller,
  в «Свойствах» видно нажатия.
- Steam → игра → поиграть пару минут. Записать замер задержек для отчёта:
  `uv run python scripts/run.py --model mlp --output vgamepad --log-latency --log-frames`
  (CSV появятся в `data\latency\`).

---

## 8. Билды

PyInstaller собирает программу только для **той системы, на которой его
запустили**. Windows-билд собирается на Windows, Linux-билд на Linux.

Перед сборкой в `models/` должны быть `hand_landmarker.task` и **новая**
`mlp.npz` (шаги 4 и 6). Скрипт сборки кладёт их рядом с программой.

### Windows

```powershell
uv run --group build python scripts/build_exe.py
```

Результат:
- `dist\GestureGamepad\GestureGamepad.exe`: запуск двойным кликом, сразу с виртуальным геймпадом;
- `dist\GestureGamepad-Windows.zip`: этот архив отдаёшь людям.

Проверка: распакуй zip в **другую** папку (например, на рабочий стол) и
запусти `GestureGamepad.exe` оттуда. Так проверяется, что программа не
зависит от репозитория. Тем, кто будет запускать, нужен драйвер
**ViGEmBus** (ссылка в `README.txt` внутри архива).

### Linux

```bash
uv run --group build python scripts/build_exe.py
```

Результат: `dist/GestureGamepad/GestureGamepad` и `dist/GestureGamepad-Linux.zip`
(около 550 МБ, это нормально: внутри Python, OpenCV и MediaPipe).
Проверка так же: распаковать в другую папку и запустить
`./GestureGamepad --output console`. Для виртуального геймпада на Linux
нужен доступ к `/dev/uinput` (пакет `steam-devices`).

После сборки на Linux верни пакеты обучения, если они ещё нужны (сборка
иногда их выкидывает):

```bash
uv sync --group train
```

### Выложить на GitHub (по желанию)

Через сайт: репозиторий на github.com → справа «Releases» → «Draft a new
release» → «Choose a tag», вписать `v1.0` → «Create new tag» → перетащить
оба zip-архива в поле внизу → «Publish release». Windows-архив удобнее
загружать прямо из Windows, Linux-архив из Linux (можно в два захода:
кнопка «Edit» у релиза).

(Утилиты `gh` на Linux у тебя нет, так что через сайт проще всего.)

---

## 9. Цифры для презентации и отчёта

Презентация: `docs/presentation/presentation.pptx` (6 слайдов на 4 минуты,
текст на английском, под каждым слайдом заметки докладчика на русском:
что говорить и сколько секунд). Её собирает скрипт
`docs/presentation/build_presentation.py`, и **все цифры лежат в одном
месте**: в блоке `NUMBERS` в самом верху этого файла. Открой его в любом
редакторе, поменяй числа и пересобери:

```bash
uv run --with python-pptx python docs/presentation/build_presentation.py
```

Что куда ставить:

| В `NUMBERS` | Откуда взять |
|---|---|
| `people`, `sessions`, `minutes` | вывод `check_recordings.py` (шаг 2): люди, сессии без `aborted`, сумма колонки `minutes` по ним |
| `f1`, `false_per_min`, `missed` | `data/results/compare_features_<время>.md` (шаг 3): строка `rule` и строки `mlp`, `cnn1d` выбранного набора |
| `feature_set` | выбранный набор словами, например `"camera (no palm side)"` |
| `flip_result` | `flip F1` MLP выбранного набора, например `"MLP F1 0.80 with the hand flipped"` |
| `cnn_seed_spread` | насколько разные F1 у `cnn1d` по seed (видно в `.csv`); если стабильна, поправь текст карточки «Time needs more data» |
| `outlier_rule_f1`, `outlier_mlp_f1` | блок `Per person` в конце вывода `compare_features`: строка `rule` и строка `mlp <набор>`, ячейка P04 (первое число = F1) |
| `latency_*` | `data/latency/run_<время>.csv` с Windows (шаг 7); прошлый замер: медиана 29 мс, p95 38 мс |

Тексты слайдов тоже в этом файле (ищи по заголовку слайда). Если какой-то
вывод не подтвердится (например, MLP больше не лучше всех), **поправь
заголовок слайда 4 и пункты слайда 6**, а не только цифры. В заметках
докладчика места для правки помечены `[ОБНОВИТЬ]`:

```bash
grep -n "ОБНОВИТЬ" docs/presentation/build_presentation.py
```

После пересборки открой `presentation.pptx` в LibreOffice Impress и пролистай:
длинное число может перенести строку. Править можно и прямо в Impress (график:
правый клик → «Изменить данные диаграммы»), но тогда **не запускай скрипт
снова**: он перезапишет ручные правки.

В `docs/developer_guide.md` (раздел 6.11) стоят цифры по 4 людям: по желанию
замени их на итоговые по 6.

---

## 10. Коммит

```bash
git status
git add config.yaml docs/
git commit -m "Final feature set: <набор>, final model on 6 people, results"
git push
```

`git status` покажет, если изменилось что-то ещё (например, `scripts/` или
`src/`): добавь и это, если правил специально.

(`data/` и `models/` в git не попадают, это правильно: там личные данные и
большие файлы.)

---

## Если что-то пошло не так

| Сообщение | Что делать |
|---|---|
| `models/mlp.npz was trained on other features; train it again` | старая модель: шаг 4 (и шаг 6 для Windows) |
| `No model at ... mlp.npz` | шаг 4 |
| `No sessions of P05` | архивы не распакованы или ID другой: шаг 1-2 |
| `SKIPPED P05_... (1).zip` | одинаковый ID у двух людей: шаг 1, «если два человека…» |
| `ModuleNotFoundError: keras` / `tensorflow` | забыл `--group train`, или `uv sync --group train` |
| `train.py failed for ...` в `compare_features` | над этой строкой будет текст ошибки самого `train.py`; запусти ту же команду вручную, чтобы увидеть всё |
| Камера не открывается | закрыть другие программы с камерой; в `config.yaml` поменять `camera.index` на 1 |
| На Windows геймпада не видно | установлен ли ViGEmBus; запущено ли с `--output vgamepad` |
