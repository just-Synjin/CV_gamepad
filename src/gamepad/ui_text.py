"""On-screen text in the participant's language (Russian or English).

OpenCV's putText knows only Latin letters, so Cyrillic is drawn with Pillow
and a TrueType font of the system (Arial on Windows, DejaVu / Noto /
Liberation on Linux). If no such font is found, the texts fall back to
English drawn by OpenCV, so the scripts still work everywhere.

The language comes from config.yaml (ui.language). All texts of the
recording and calibration windows are in TEXTS; finger and pose names used
by the recording protocol are there too (see protocol.Target.text).
"""

from __future__ import annotations

import glob
import platform
from functools import lru_cache

import cv2
import numpy as np

TEXTS = {
    "en": {
        "LEFT": "LEFT", "RIGHT": "RIGHT",
        "thumb": "THUMB", "index": "INDEX", "middle": "MIDDLE", "ring": "RING", "pinky": "PINKY",
        "fist": "FIST", "flip": "FLIP {side} palm", "flip_both": "FLIP both palms",
        "relax": "RELAX both hands",
        "hand_fingers": "{side} {fingers}",
        "shape_point": "POINT (only index up)", "shape_thumb_up": "THUMB UP",
        "shape_v_sign": "V SIGN (index+middle up)", "shape_horns": "HORNS (index+pinky up)",
        "now": "NOW: {text}", "next": "NEXT: {text}",
        "follow_dots": "FOLLOW THE DOTS WITH YOUR HANDS",
        "get_ready": "get ready {sec:.1f}",
        "show_both": "SHOW BOTH HANDS",
        "start": "Show both hands, press SPACE to start",
        "hands_seen": "hands seen: {n}",
        "recording_hold": "RECORDING - hold still",
        "cal_neutral": "Relax both hands: open, palms to the camera",
        "cal_thumb": "Fold both THUMBS across the palm",
        "cal_index": "Bend both INDEX fingers fully",
        "cal_middle": "Bend both MIDDLE fingers fully",
        "cal_ring": "Bend both RING fingers fully",
        "cal_pinky": "Bend both LITTLE fingers fully",
        "cal_step": "{step}/{total}  {text}",
    },
    "ru": {
        "LEFT": "ЛЕВАЯ", "RIGHT": "ПРАВАЯ",
        "thumb": "большой", "index": "указательный", "middle": "средний", "ring": "безымянный",
        "pinky": "мизинец",
        "fist": "кулак", "flip": "ПЕРЕВЕРНИ {side_acc} ладонь", "flip_both": "ПЕРЕВЕРНИ обе ладони",
        "relax": "РАССЛАБЬ обе руки",
        "hand_fingers": "{side}: {fingers}",
        "shape_point": "УКАЗКА",
        "shape_thumb_up": "ЛАЙК",
        "shape_v_sign": "ВИКТОРИЯ",
        "shape_horns": "КОЗА",
        "now": "СЕЙЧАС: {text}", "next": "ДАЛЬШЕ: {text}",
        "follow_dots": "ВЕДИ ЛАДОНИ ЗА ТОЧКАМИ",
        "get_ready": "приготовься {sec:.1f}",
        "show_both": "ПОКАЖИ ОБЕ РУКИ",
        "start": "Покажи обе руки и нажми ПРОБЕЛ",
        "hands_seen": "рук видно: {n}",
        "recording_hold": "ЗАПИСЬ - держи позу",
        "cal_neutral": "Расслабь обе руки, ладонями к камере",
        "cal_thumb": "Прижми БОЛЬШИЕ пальцы к ладоням",
        "cal_index": "Согни до упора УКАЗАТЕЛЬНЫЕ на обеих руках",
        "cal_middle": "Согни до упора СРЕДНИЕ на обеих руках",
        "cal_ring": "Согни до упора БЕЗЫМЯННЫЕ на обеих руках",
        "cal_pinky": "Согни до упора МИЗИНЦЫ на обеих руках",
        "cal_step": "{step}/{total}  {text}",
    },
}
# "ПЕРЕВЕРНИ ЛЕВУЮ ладонь": the side in the accusative case.
SIDE_ACCUSATIVE_RU = {"LEFT": "ЛЕВУЮ", "RIGHT": "ПРАВУЮ"}

FONT_CANDIDATES = {
    "Windows": [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arial.ttf"],
    "Darwin": ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
               "/Library/Fonts/Arial Bold.ttf"],
    "Linux": ["/usr/share/fonts/**/DejaVuSans-Bold.ttf", "/usr/share/fonts/**/NotoSans-Bold.ttf",
              "/usr/share/fonts/**/LiberationSans-Bold.ttf", "/usr/share/fonts/**/DejaVuSans.ttf"],
}


@lru_cache(maxsize=1)
def find_font() -> str | None:
    for pattern in FONT_CANDIDATES.get(platform.system(), []):
        found = glob.glob(pattern, recursive=True)
        if found:
            return found[0]
    return None


@lru_cache(maxsize=16)
def _font(size: int):
    from PIL import ImageFont
    return ImageFont.truetype(find_font(), size)


class UIText:
    """Translations plus drawing for one language.

    Positions are the top-left corner of the text and sizes are in pixels
    (letter height), for both renderers."""

    def __init__(self, language: str = "ru") -> None:
        if language not in TEXTS:
            raise ValueError(f"Unknown ui.language {language!r}, use one of {sorted(TEXTS)}")
        if language != "en" and find_font() is None:
            print("WARNING: no font with Cyrillic letters found, showing texts in English.")
            language = "en"
        self.language = language
        self.use_pillow = find_font() is not None

    def tr(self, key: str, **values) -> str:
        if self.language == "ru" and "side" in values:
            values.setdefault("side_acc", SIDE_ACCUSATIVE_RU.get(values["side"], values["side"]))
        return TEXTS[self.language][key].format(**values)

    def width(self, text: str, size: int) -> int:
        if self.use_pillow:
            left, _, right, _ = _font(size).getbbox(text)
            return right - left
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size / 22, 2)[0][0]

    def fit_size(self, text: str, size: int, max_width: int, min_size: int = 12) -> int:
        """Largest size <= size at which the text fits max_width."""
        while size > min_size and self.width(text, size) > max_width:
            size -= 1
        return size

    def draw(self, frame: np.ndarray, items: list[tuple[str, tuple[int, int], int, tuple]]) -> None:
        """Draw several texts at once: (text, (x, y) top-left, size px, BGR colour).

        All texts of a frame go in one call: with Pillow the frame is
        converted once, not once per text."""
        if not items:
            return
        if not self.use_pillow:
            for text, (x, y), size, color in items:
                cv2.putText(frame, text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 22,
                            color, 2)
            return
        from PIL import Image, ImageDraw
        image = Image.fromarray(frame[:, :, ::-1])  # BGR -> RGB
        canvas = ImageDraw.Draw(image)
        for text, (x, y), size, (b, g, r) in items:
            canvas.text((x, y), text, font=_font(size), fill=(r, g, b))
        frame[:] = np.asarray(image)[:, :, ::-1]
