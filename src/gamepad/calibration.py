"""Per-user calibration: finger bend angles in known poses.

For each hand we store the median bend of *every* finger in every pose:
"neutral" (relaxed open hand) and one pose per finger ("index" = only the
index finger bent, ...). The rule model needs only the diagonal (finger X
in pose X) and the neutral row; the rest shows how much the other fingers
move along, which is useful for the report.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from gamepad.config import resolve_path
from gamepad.features import Finger

NEUTRAL = "neutral"
POSES = [NEUTRAL] + [f.value for f in Finger]


@dataclass(frozen=True)
class HandCalibration:
    poses: dict[str, dict[Finger, float]]  # pose -> finger -> median bend (degrees)

    def neutral(self, finger: Finger) -> float:
        return self.poses[NEUTRAL][finger]

    def bent(self, finger: Finger) -> float:
        return self.poses[finger.value][finger]

    def margin(self, finger: Finger) -> float:
        """How many degrees separate relaxed and bent. Small = unreliable."""
        return self.bent(finger) - self.neutral(finger)


@dataclass(frozen=True)
class Calibration:
    hands: dict[str, HandCalibration]  # by side: "L", "R"
    created: str = ""

    def save(self, path: Path) -> None:
        data = {
            "created": self.created or time.strftime("%Y-%m-%d %H:%M"),
            "hands": {
                side: {pose: {f.value: round(v, 1) for f, v in values.items()}
                       for pose, values in hand.poses.items()}
                for side, hand in self.hands.items()
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
        hands = {
            side: HandCalibration({pose: {Finger(k): float(v) for k, v in values.items()}
                                   for pose, values in poses.items()})
            for side, poses in data["hands"].items()
        }
        return cls(hands=hands, created=data.get("created", ""))


def calibration_path(cfg: dict, user: str) -> Path:
    return resolve_path(cfg["paths"]["calibration_dir"]) / f"{user}.yaml"
