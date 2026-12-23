"""Quality check of recorded sessions, before they go into training.

Three kinds of checks for one session folder:

1. Integrity: all files there, every file has one row per frame, the
   timeline rebuilt from the saved seed gives the same labels as labels.csv.
2. Capture quality: real FPS, longest pause between frames, how often each
   hand was lost.
3. Did the participant do what was asked? The rule baseline is run on the
   recording with the participant's own calibration and compared with the
   labels. This is *agreement*, not accuracy: the rule model makes its own
   mistakes. But a very low agreement means something is wrong with the
   session: left and right swapped, the participant lagging behind the bar,
   or a shallow calibration. Only "hold" frames count (not "transition").

Warnings do not delete anything; they are for a human to look at.
"""

from __future__ import annotations

import csv
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from gamepad.calibration import Calibration
from gamepad.features import Finger, compute_features
from gamepad.models.rule import RuleModel
from gamepad.recording.protocol import PROTOCOL_VERSION, SIDES, build_flip_protocol, build_protocol

REQUIRED = ("meta.yaml", "labels.csv", "landmarks.npz")
MIN_FPS = 20.0
MAX_GAP_MS = 250.0         # a longer pause between two frames = the camera stalled
MIN_VISIBLE = 0.90         # each hand seen in at least 90 % of the frames
MIN_PRESS_AGREEMENT = 0.70  # rule says "bent" for at least 70 % of asked-for bends
MAX_REST_FALSE = 0.05       # rule says "bent" for at most 5 % of fingers at rest
MIN_FLIP_AGREEMENT = 0.70
MIN_FLIP_PRESS_AGREEMENT = 0.50  # bends on a flipped hand (protocol 5): the rule sees them worse
SCORE_BENT = 0.5            # rule score above this counts as "bent"
FACING_BACK = -0.25         # palm facing below this counts as flipped (config palm.back_press)


@dataclass
class Report:
    folder: Path
    stats: dict[str, float | int | str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "BAD" if self.errors else "WARN" if self.warnings else "OK"


def find_sessions(root: Path) -> list[Path]:
    """Every <participant>/<session>/ folder with a meta.yaml under root."""
    return sorted(p.parent for p in root.glob("P[0-9][0-9]/S[0-9][0-9]_*/meta.yaml"))


# What may be inside a participant's zip: P03/S01_normal/<file>, nothing else.
MEMBER = re.compile(r"P\d{2}/S\d{2}_[a-z0-9]+/[A-Za-z0-9_.]+")


def unpack_zips(root: Path, log=print) -> None:
    """Extract every P??_S??_*.zip whose session folder does not exist yet.

    The zips come from other people's computers, so their content is
    checked before extracting: only the expected file layout is allowed,
    never absolute paths or "..", which could write outside the folder.
    Every file must also lie in the zip's *own* session folder: a renamed
    or duplicated zip ("P05_S01_normal (1).zip" when two people used the
    same ID) would otherwise overwrite a session that is already there."""
    for archive in sorted(root.glob("P[0-9][0-9]_S[0-9][0-9]_*.zip")):
        participant, session = archive.stem.split("_", 1)
        folder = f"{participant}/{session}/"
        if (root / participant / session).exists():
            continue
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            bad = [n for n in names if not (MEMBER.fullmatch(n) and n.startswith(folder))]
            if bad:
                log(f"SKIPPED {archive.name}: files outside {folder} inside, e.g. {bad[0]} "
                    "(renamed zip or the same participant ID twice? rename it by hand)")
                continue
            z.extractall(root, members=names)
        log(f"Unpacked {archive.name}")


def _video_frames(path: Path) -> int:
    video = cv2.VideoCapture(str(path))
    try:
        return int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()


def check_session(folder: Path) -> Report:
    rep = Report(folder)
    missing = [name for name in REQUIRED if not (folder / name).exists()]
    if missing:
        rep.errors.append(f"missing files: {', '.join(missing)}")
        return rep

    meta = yaml.safe_load((folder / "meta.yaml").read_text(encoding="utf-8"))
    with (folder / "labels.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # np.load on an npz is lazy: every data[key] unpacks that array again.
    # Read each array once into a plain dict, the per-frame loop below would
    # otherwise unpack the whole file for every frame.
    with np.load(folder / "landmarks.npz") as npz:
        data = {k: npz[k] for k in npz.files}
    t = data["t"]
    n = len(rows)
    rep.stats.update(frames=n, minutes=round(float(t[-1]) / 60, 2) if n else 0.0,
                     protocol=meta.get("protocol_version", "?"))

    # --- 1. integrity -------------------------------------------------------
    if meta.get("aborted"):
        rep.warnings.append("session was stopped early (aborted)")
    if meta.get("protocol_version") != PROTOCOL_VERSION:
        rep.warnings.append(f"old protocol version {meta.get('protocol_version')} "
                            f"(current {PROTOCOL_VERSION})")
    sizes = {"labels.csv": n, "landmarks t": len(t)}
    sizes |= {f"landmarks {k}": len(v) for k, v in data.items() if k != "t"}
    if meta.get("images"):
        sizes |= {f"hand_{s}.mp4": _video_frames(folder / f"hand_{s}.mp4") for s in SIDES}
    if len(set(sizes.values())) != 1:
        rep.errors.append("files disagree on the frame count: "
                          + ", ".join(f"{k}={v}" for k, v in sizes.items()))
        return rep
    if n == 0:
        rep.errors.append("no frames")
        return rep
    if not (folder / "calibration.yaml").exists():
        rep.warnings.append("no calibration.yaml: rule agreement not checked")

    try:
        if meta.get("protocol_mode", "full") == "flip":  # recordings before the flip mode have no key
            protocol = build_flip_protocol(int(meta["seed"]))
        else:
            protocol = build_protocol(int(meta["seed"]), int(meta.get("protocol_version", 0)))
    except ValueError:  # versions 1-3 cannot be rebuilt any more
        protocol = None
    if protocol is not None:
        mismatched = sum(1 for row, ti in zip(rows, t) if protocol.phase_at(float(ti)) != row["phase"])
        if mismatched:
            rep.errors.append(f"labels differ from the timeline rebuilt from the seed in {mismatched} frames")

    # --- 2. capture quality -------------------------------------------------
    gaps_ms = np.diff(t) * 1000 if n > 1 else np.array([0.0])
    fps = (n - 1) / float(t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 0.0
    rep.stats.update(fps=round(fps, 1), max_gap_ms=round(float(gaps_ms.max()), 0))
    if fps < MIN_FPS:
        rep.warnings.append(f"low FPS {fps:.1f}")
    if gaps_ms.max() > MAX_GAP_MS:
        rep.warnings.append(f"camera paused for {gaps_ms.max():.0f} ms")
    for side in SIDES:
        seen = float(np.mean([r[f"{side}_visible"] == "1" for r in rows]))
        rep.stats[f"{side}_visible"] = round(seen, 3)
        if seen < MIN_VISIBLE:
            rep.warnings.append(f"{side} hand seen only in {seen:.0%} of frames")

    # --- 3. agreement with the rule baseline --------------------------------
    if (folder / "calibration.yaml").exists():
        _rule_agreement(folder, meta, rows, data, rep)
    return rep


def _rule_agreement(folder: Path, meta: dict, rows: list[dict], data: dict, rep: Report) -> None:
    try:
        model = RuleModel(Calibration.load(folder / "calibration.yaml"))
    except ValueError as e:  # calibration from an older feature version
        rep.warnings.append(f"calibration not usable: {e}")
        return
    cam = meta.get("camera", {})
    size = (int(cam.get("width", 640)), int(cam.get("height", 480)))
    mirrored = bool(cam.get("mirror", True))

    press_hits = press_total = rest_false = rest_total = flip_hits = flip_total = 0
    flip_press_hits = flip_press_total = 0
    per_finger = {(s, f): [0, 0] for s in SIDES for f in Finger}  # hits, total of asked-for bends
    for i, row in enumerate(rows):
        if row["phase"] != "hold":
            continue
        for side in SIDES:
            if row[f"{side}_visible"] != "1":
                continue
            feat = compute_features(data[f"{side}_image"][i].astype(np.float64),
                                    data[f"{side}_world"][i].astype(np.float64),
                                    side, mirrored, size)
            scores = model.predict(feat)
            if row[f"{side}_flip"] == "1":
                flip_total += 1
                flip_hits += feat.palm_facing < FACING_BACK
                # Asked-for bends of a flipped hand: counted apart, the rule's
                # angles from the back of the hand are less reliable.
                for finger in Finger:
                    if row[f"{side}_{finger.value}"] == "1":
                        flip_press_total += 1
                        flip_press_hits += scores.get(finger, 0.0) >= SCORE_BENT
                continue
            for finger in Finger:
                bent = scores.get(finger, 0.0) >= SCORE_BENT
                if row[f"{side}_{finger.value}"] == "1":
                    press_total += 1
                    press_hits += bent
                    per_finger[(side, finger)][0] += bent
                    per_finger[(side, finger)][1] += 1
                elif row["kind"] == "neutral":
                    rest_total += 1
                    rest_false += bent

    if press_total:
        agreement = press_hits / press_total
        rep.stats["press_agree"] = round(agreement, 3)
        if agreement < MIN_PRESS_AGREEMENT:
            rep.warnings.append(f"asked-for bends seen by the rule model only {agreement:.0%} "
                                "(left/right swapped? shallow calibration?)")
        rated = {k: h / tot for k, (h, tot) in per_finger.items() if tot}
        (side, finger), worst = min(rated.items(), key=lambda kv: kv[1])
        rep.stats["worst_finger"] = f"{side}_{finger.value} {worst:.0%}"
    if rest_total:
        false_rate = rest_false / rest_total
        rep.stats["rest_false"] = round(false_rate, 3)
        if false_rate > MAX_REST_FALSE:
            rep.warnings.append(f"fingers look bent in {false_rate:.0%} of rest frames")
    if flip_total:
        flips = flip_hits / flip_total
        rep.stats["flip_agree"] = round(flips, 3)
        if flips < MIN_FLIP_AGREEMENT:
            rep.warnings.append(f"palm flips seen only in {flips:.0%} of flip frames")
    if flip_press_total:
        agreement = flip_press_hits / flip_press_total
        rep.stats["flip_press_agree"] = round(agreement, 3)
        if agreement < MIN_FLIP_PRESS_AGREEMENT:
            rep.warnings.append(f"bends of a flipped hand seen by the rule model only {agreement:.0%}")
