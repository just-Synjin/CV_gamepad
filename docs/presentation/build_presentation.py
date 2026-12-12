"""Build the 4-minute course presentation (docs/presentation/presentation.pptx).

All numbers are in NUMBERS below: change them there and run again
(the numbers come from scripts/check_recordings.py and
scripts/compare_features.py, see docs/runbook_ru.md, step 9).

Run:  uv run --with python-pptx python docs/presentation/build_presentation.py
The .pptx can also be edited by hand in LibreOffice Impress or PowerPoint
(charts: right click -> Edit data); a rebuild overwrites hand edits.
Speaker notes (in Russian) are under every slide.
"""

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# NUMBERS: update these when the data of all participants is in.
# ---------------------------------------------------------------------------
NUMBERS = {
    "people": 4,                 # participants in the dataset
    "sessions": 10,              # complete sessions (aborted ones not counted)
    "minutes": 56,               # recorded minutes in those sessions
    "seeds": 3,                  # training runs per person and model
    "feature_set": "camera + palm side",  # feature set of the MLP in the results
    # Mean over people (leave-one-person-out) and seeds.
    "f1": {"Rule": 0.74, "MLP": 0.75, "1D-CNN": 0.65},          # macro F1, palm to camera
    "false_per_min": {"Rule": 3.3, "MLP": 2.3, "1D-CNN": 4.3},  # false presses per minute
    "missed": {"Rule": "7%", "MLP": "13%", "1D-CNN": "11%"},    # asked-for presses never made
    "cnn_seed_spread": "±0.1",   # how much the 1D-CNN's F1 moved between seeds
    "latency_median_ms": 29,     # end to end, Windows, run.py --log-latency
    "latency_p95_ms": 38,
    # Flipped hand (LT/RT held + a finger). Fill in after compare_features.py
    # with protocol 5 data, e.g. "MLP F1 0.80 with the hand flipped".
    "flip_result": "measured on the new recordings (protocol 5)",
    # The participant whose hand style differs (rule vs MLP F1 on him).
    "outlier_rule_f1": 0.86,
    "outlier_mlp_f1": 0.69,
}
AUTHOR = "Bogdan Tiutiushev"
COURSE = "Computer Vision · FMI, Sofia University · 2026"
OUT = Path(__file__).resolve().parent / "presentation.pptx"

# Palette: a dark "controller" navy, buttons in the Xbox colours as the motif.
NAVY = RGBColor(0x14, 0x17, 0x2B)
INK = RGBColor(0x1D, 0x22, 0x33)
MUTED = RGBColor(0x6B, 0x73, 0x94)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xF1, 0xF3, 0xF9)
GREEN = RGBColor(0x2B, 0xC2, 0x6F)   # A
RED = RGBColor(0xF0, 0x4E, 0x55)     # B
BLUE = RGBColor(0x3D, 0x7E, 0xF0)    # X
AMBER = RGBColor(0xF5, 0xB0, 0x2E)   # Y
HEAD, BODY = "Arial", "Calibri"
W, H = Inches(13.333), Inches(7.5)


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    """A text box. runs: a string, or a list of paragraphs, each a string or
    a list of (text, {size, color, bold}) pieces."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paragraphs = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6) if len(paragraphs) > 1 else Pt(0)
        pieces = [(para, {})] if isinstance(para, str) else para
        for piece, opt in pieces:
            r = p.add_run()
            r.text = piece
            r.font.name = opt.get("font", font)
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", bold)
            r.font.color.rgb = opt.get("color", color)
    return box


def shape(slide, kind, x, y, w, h, fill, line=None, name=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def button(slide, x, y, d, letter, color, size=20):
    """The motif: a round gamepad button with a letter."""
    s = shape(slide, MSO_SHAPE.OVAL, x, y, d, d, color, name=f"button {letter}")
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = letter
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(size), True, WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def background(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def title(slide, words, color=INK):
    text(slide, 0.6, 0.45, 12.1, 0.9, words, size=34, bold=True, font=HEAD, color=color,
         name="title")


def notes(slide, words):
    slide.notes_slide.notes_text_frame.text = words


def bar_chart(slide, x, y, w, h, heading, values: dict, fmt, colors, max_value=None):
    data = CategoryChartData()
    data.categories = list(values)
    data.add_series(heading, list(values.values()))
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y),
                                Inches(w), Inches(h), data)
    gf.name = heading
    chart = gf.chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = heading
    t = chart.chart_title.text_frame.paragraphs[0].runs[0].font
    t.size, t.bold, t.name, t.color.rgb = Pt(16), True, BODY, INK
    plot = chart.plots[0]
    plot.gap_width = 70
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format, labels.number_format_is_linked = fmt, False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size, labels.font.bold, labels.font.name = Pt(16), True, BODY
    labels.font.color.rgb = INK
    for point, color in zip(plot.series[0].points, colors):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color
    va = chart.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale = 0
    if max_value:
        va.maximum_scale = max_value
    ca = chart.category_axis
    ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(15), BODY
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = MUTED
    return chart


def main() -> None:
    n = NUMBERS
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    blank = prs.slide_layouts[6]

    # 1. Title ---------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, NAVY)
    for (dx, dy), (letter, color) in zip(((1.0, 0.0), (2.0, 1.0), (0.0, 1.0), (1.0, 2.0)),
                                         (("Y", AMBER), ("B", RED), ("X", BLUE), ("A", GREEN))):
        button(s, 9.6 + dx * 0.95, 1.0 + dy * 0.95, 0.8, letter, color, size=24)
    text(s, 0.7, 2.2, 8.6, 2.2, "Gesture-Controlled Virtual Gamepad", size=48, bold=True,
         font=HEAD, color=WHITE, name="title")
    text(s, 0.7, 4.3, 8.6, 1.0, "Two hands and a webcam become an Xbox controller "
         "for almost any game", size=22, color=RGBColor(0xC9, 0xCF, 0xE8))
    text(s, 0.7, 6.3, 11.5, 0.5, [[(AUTHOR, {"bold": True, "color": WHITE}),
                                   ("   ·   " + COURSE, {"color": RGBColor(0x9A, 0xA3, 0xC7)})]],
         size=16)
    notes(s, "~20 с. Привет, я Богдан. Мой проект: виртуальный геймпад Xbox, которым "
             "управляют руками перед обычной веб-камерой. Никакого железа: Steam видит "
             "обычный контроллер, поэтому работает почти в любой игре.")

    # 2. How it works --------------------------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, WHITE)
    title(s, "From a webcam to an Xbox controller")
    stages = [("Perception", "camera + MediaPipe:\n21 points per hand, ~30 FPS", BLUE),
              ("Recognition", "features + finger model:\nscore per finger", GREEN),
              ("Control", "hysteresis, stick rings,\nOne Euro smoothing", AMBER),
              ("Output", "virtual Xbox pad\nat a fixed 60 Hz", RED)]
    x = 0.6
    for i, (name, desc, color) in enumerate(stages):
        card = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.65, 2.75, 1.75, TINT, name=f"agent {name}")
        card.adjustments[0] = 0.12
        button(s, x + 0.2, 1.85, 0.5, str(i + 1), color, size=16)
        text(s, x + 0.85, 1.9, 1.8, 0.45, name, size=18, bold=True, font=HEAD)
        text(s, x + 0.2, 2.5, 2.4, 0.85, desc, size=14, color=MUTED)
        if i < 3:
            shape(s, MSO_SHAPE.RIGHT_ARROW, x + 2.83, 2.35, 0.3, 0.35, MUTED, name="arrow")
        x += 3.2
    text(s, 0.6, 3.6, 12, 0.4, "Four agents in their own threads; between them a mailbox that keeps "
         "only the newest message, so delay can never pile up.", size=14, color=MUTED)
    # Layout and latency
    text(s, 0.6, 4.35, 6.4, 0.45, "Control layout (both hands mirror each other)", size=18,
         bold=True, font=HEAD)
    rows = [("Palm inside its ring", "stick"),
            ("Index / middle / ring / little finger", "A B X Y  ·  D-pad"),
            ("Thumb", "RB  ·  LB"),
            ("Back of the hand to the camera", "RT  ·  LT")]
    for i, (what, does) in enumerate(rows):
        yy = 4.95 + i * 0.5
        text(s, 0.6, yy, 4.2, 0.45, what, size=15)
        text(s, 4.8, yy, 2.6, 0.45, does, size=15, bold=True)
    stat = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 8.3, 4.35, 4.4, 2.5, NAVY, name="latency")
    stat.adjustments[0] = 0.1
    text(s, 8.6, 4.55, 3.8, 1.2, f"{n['latency_median_ms']} ms", size=60, bold=True, font=HEAD,
         color=GREEN)
    text(s, 8.6, 5.8, 3.8, 0.9, f"camera frame → virtual pad, median\n(95 % within "
         f"{n['latency_p95_ms']} ms)", size=15, color=WHITE)
    notes(s, "~40 с. Четыре агента, каждый в своём потоке. Восприятие: камера и MediaPipe, "
             "21 точка на руку. Распознавание: признаки и модель пальцев. Управление: "
             "гистерезис, чтобы кнопки не мигали, кольца стиков и сглаживание. Выход: "
             "виртуальный геймпад, 60 раз в секунду. Между агентами почтовый ящик на одно "
             "сообщение: старые кадры выкидываются, задержка не копится. "
             "Раскладка: ладонь в кольце — стик, пальцы — кнопки, перевернуть руку — курок. "
             "Задержка от кадра до геймпада: медиана 29 мс. [ОБНОВИТЬ, если мерил заново]")

    # 3. Research question and data -----------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, WHITE)
    title(s, "Which recognizer is best for playing?")
    text(s, 0.6, 1.4, 12, 0.9, "Best trade-off between accuracy, false button presses and "
         "delay, for a person the system has never seen", size=20, color=MUTED)
    for i, (value, label) in enumerate(((str(n["people"]), "people"),
                                        (str(n["sessions"]), "recorded sessions"),
                                        (f"{n['minutes']}", "minutes, labelled per frame"))):
        xx = 0.6 + i * 2.75
        card = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, xx, 2.5, 2.45, 1.9, TINT, name=f"stat {label}")
        card.adjustments[0] = 0.1
        text(s, xx + 0.25, 2.6, 2.0, 1.0, value, size=54, bold=True, font=HEAD, color=NAVY)
        text(s, xx + 0.25, 3.65, 2.0, 0.7, label, size=15, color=MUTED)
    models = [("R", "Rule", "bend angle vs. the user's calibration", AMBER),
              ("M", "MLP", "one frame of one hand", GREEN),
              ("C", "1D-CNN", "the last 15 frames: how the hand moved", BLUE)]
    text(s, 9.0, 2.5, 3.8, 0.45, "Three recognizers", size=18, bold=True, font=HEAD)
    for i, (letter, name, desc, color) in enumerate(models):
        yy = 3.05 + i * 0.75
        button(s, 9.0, yy, 0.5, letter, color, size=15)
        text(s, 9.65, yy, 3.3, 0.5, [[(name + "  ", {"bold": True}), (desc, {"color": MUTED})]],
             size=14, anchor=MSO_ANCHOR.MIDDLE)
    bullets = ["The window shows a pose with a countdown bar, so every camera frame gets its "
               "label automatically (palm side, five fingers per hand)",
               "Test = one whole person left out of training (never random frames: "
               "neighbouring frames are near copies and would leak)",
               "Metrics: F1 per finger, false presses per minute, missed presses, delay"]
    text(s, 0.6, 4.85, 8.0, 2.3, [[("•  " + b, {})] for b in bullets], size=15)
    notes(s, f"~45 с. Исследовательский вопрос: какой распознаватель даёт лучший компромисс "
             f"между точностью, ложными нажатиями и задержкой, причём на человеке, которого "
             f"система не видела. Данные свои: {n['people']} человек, {n['sessions']} сессий, "
             f"около {n['minutes']} минут [ОБНОВИТЬ все три]. Программа записи показывает позу и "
             f"полоску обратного отсчёта, поэтому каждый кадр размечен автоматически. "
             f"Тестируем на человеке, которого вообще не было в обучении. Случайное деление "
             f"кадров было бы утечкой данных: соседние кадры почти одинаковые. Сравниваем "
             f"три подхода: правило по углам сгиба, MLP на одном кадре и 1D-CNN на "
             f"последних 15 кадрах, то есть временную модель.")

    # 4. Results -------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, WHITE)
    title(s, "The one-frame MLP gives the best trade-off")
    colors = [AMBER, GREEN, BLUE]
    bar_chart(s, 0.6, 1.45, 5.9, 4.3, "Macro F1 (higher is better)", n["f1"], "0.00", colors,
              max_value=1.0)
    bar_chart(s, 6.8, 1.45, 5.9, 4.3, "False presses per minute (lower is better)",
              n["false_per_min"], "0.0", colors)
    missed = "   ·   ".join(f"{k} {v}" for k, v in n["missed"].items())
    text(s, 0.6, 5.95, 12.1, 0.45, [[("Missed presses:  ", {"bold": True}), (missed, {})]], size=15)
    text(s, 0.6, 6.45, 12.1, 0.8, f"Leave-one-person-out, {n['people']} people, mean of "
         f"{n['seeds']} training runs. MLP features: {n['feature_set']}. Both learned models run "
         f"in plain numpy in under 0.1 ms per hand.", size=13, color=MUTED)
    notes(s, "~50 с. [ОБНОВИТЬ цифры на графиках и в подписи: NUMBERS в "
             "build_presentation.py, строки выбранного набора из compare_features.] "
             "Главный результат. MLP, которая смотрит на один кадр, даёт лучший компромисс: "
             "F1 не хуже правила, а ложных нажатий меньше. Правило ошибается в основном при "
             "переворотах ладони, MLP этого почти не делает. Временная 1D-CNN, которая, как я "
             "ожидал, должна была выиграть, на таком объёме данных проигрывает, и от запуска к "
             "запуску её F1 гуляет примерно на 0.1. Пропуски у моделей выше, чем у правила: "
             "это цена меньшего числа ложных нажатий.")

    # 5. Lessons -------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, WHITE)
    title(s, "What the data taught us")
    cards = [
        ("!", RED, "Shortcut learning",
         "In the first recordings a flipped hand never had a bent finger, and the palm side "
         "was a model input. The MLP learned \"back of the hand = nothing pressed\": buttons "
         "died while LT/RT was held.",
         f"Fix: new protocol with presses on a flipped hand + ablation of the features. "
         f"Result: {n['flip_result']}."),
        ("P", AMBER, "People hold their hands differently",
         "One participant spreads the thumb far and bends deeper than anyone else. "
         f"Rule F1 on him {n['outlier_rule_f1']:.2f} (calibrated to him), MLP "
         f"{n['outlier_mlp_f1']:.2f} (never saw such a hand).",
         "Next step: fast per-user adaptation from a few examples."),
        ("T", BLUE, "Time needs more data",
         "The temporal 1D-CNN should see how a finger moves, but with this little data it "
         f"overfits: F1 moves by {n['cnn_seed_spread']} between training runs.",
         "Next step: more people, then sequence models again."),
    ]
    for i, (letter, color, head, body, after) in enumerate(cards):
        xx = 0.6 + i * 4.1
        card = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, xx, 1.55, 3.8, 5.0, TINT, name=f"lesson {head}")
        card.adjustments[0] = 0.06
        button(s, xx + 0.3, 1.8, 0.65, letter, color, size=20)
        text(s, xx + 0.3, 2.65, 3.2, 0.8, head, size=19, bold=True, font=HEAD)
        text(s, xx + 0.3, 3.45, 3.2, 2.2, body, size=14)
        text(s, xx + 0.3, 5.15, 3.2, 1.4, after, size=14, bold=True, color=NAVY)
    notes(s, "~45 с. Три урока. Первый: shortcut learning. Сеть выучила короткий путь: "
             "раз в данных у перевёрнутой руки пальцы всегда прямые, при перевёрнутой руке "
             "ничего не нажимается. В игре это значит, что при зажатом курке не работают "
             "кнопки. Исправил двумя вещами: новый протокол записи, где пальцы сгибаются на "
             "перевёрнутой руке, и сравнение наборов признаков. [ОБНОВИТЬ результат: flip F1 "
             "выбранного набора.] Второй: люди держат руки по-разному. На одном участнике "
             "правило, откалиброванное под него, лучше сети, отсюда идея быстрой подстройки "
             "под пользователя. Третий: временной модели нужно больше данных.")

    # 6. Conclusion ----------------------------------------------------------
    s = prs.slides.add_slide(blank)
    background(s, NAVY)
    text(s, 0.7, 0.7, 11.9, 0.9, "Takeaways", size=36, bold=True, font=HEAD, color=WHITE,
         name="title")
    points = [("A", GREEN, f"A webcam is enough for a playable gamepad: {n['latency_median_ms']} ms "
                           "from frame to pad, any Steam game"),
              ("B", RED, "Count false presses, not only accuracy: they decide whether "
                         "it is playable"),
              ("X", BLUE, "Simple one-frame MLP beats the temporal model on this much data"),
              ("Y", AMBER, "The data decides: shortcuts and different hands show up only "
                           "when testing on new people")]
    for i, (letter, color, words) in enumerate(points):
        yy = 1.95 + i * 1.0
        button(s, 0.7, yy, 0.65, letter, color, size=22)
        text(s, 1.65, yy, 10.9, 0.65, words, size=20, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.7, 6.3, 11.9, 0.6, "Live demo  →", size=26, bold=True, font=HEAD, color=GREEN)
    notes(s, "~30 с. Итоги: веб-камеры хватает для играбельного геймпада; ложные нажатия "
             "важнее голой точности; простая MLP на одном кадре на таком объёме данных "
             "лучше временной модели; и проблемы видны только при тесте на новых людях. "
             "Дальше: подстройка под пользователя и комбо-жесты. Переходим к демо.")

    prs.core_properties.author = AUTHOR
    prs.core_properties.title = "Gesture-Controlled Virtual Gamepad"
    prs.save(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
