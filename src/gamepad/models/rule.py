"""Rule baseline: finger bend compared with the user's calibration.

Every recognition model returns the same thing: a score in [0, 1] per finger,
"how bent is this finger". Here it is simple geometry; later the MLP returns
a probability in the same place, so the control stage does not change.
"""

import numpy as np

from gamepad.calibration import Calibration
from gamepad.features import Finger, HandFeatures


class RuleModel:
    name = "rule"

    def __init__(self, calibration: Calibration) -> None:
        self.calibration = calibration

    def predict(self, feat: HandFeatures, world: np.ndarray | None = None) -> dict[Finger, float]:
        """Score per finger: 0 = relaxed as in calibration, 1 = bent as in
        calibration, clipped to [0, 1]. Empty dict if this hand was not
        calibrated (the controller then treats it as no input). `world`
        (3D landmarks) is not needed here; learned models use it."""
        hand = self.calibration.hands.get(feat.side)
        if hand is None:
            return {}
        scores = {}
        for finger in Finger:
            span = hand.margin(finger)
            if span <= 1e-6:  # broken calibration for this finger: never press
                scores[finger] = 0.0
                continue
            score = (feat.bend[finger] - hand.neutral(finger)) / span
            scores[finger] = min(max(score, 0.0), 1.0)
        return scores
