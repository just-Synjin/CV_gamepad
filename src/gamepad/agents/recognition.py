"""Recognition agent: landmarks -> features and per-finger scores.

The model is anything with `predict(HandFeatures, world landmarks) ->
{Finger: score 0..1}`: the rule baseline (models/rule.py) or the MLP
(models/mlp.py), chosen in config.yaml (recognition.model). The agent sees messages in time order
with their timestamps, so a model that looks at a sequence of frames can
keep its own history here. Note: the input slot drops frames when this
stage is slower than the camera (see LatestSlot.dropped); a sequence model
would then see gaps.
"""

import threading
import time

from gamepad.agents.base import POLL_S, Agent
from gamepad.features import compute_features
from gamepad.latest import LatestSlot
from gamepad.messages import RecognizedMsg, TrackedMsg
from gamepad.tracking import image_size


class RecognitionAgent(Agent):
    def __init__(self, model, mirrored: bool, inp: LatestSlot[TrackedMsg],
                 out: LatestSlot[RecognizedMsg], stop: threading.Event) -> None:
        super().__init__("recognition", stop)
        self.model, self.mirrored = model, mirrored
        self.inp, self.out = inp, out

    def loop(self) -> None:
        while self.running:
            msg = self.inp.get(timeout=POLL_S)
            if msg is None:  # nothing new yet: go back and check the stop signal
                continue
            frame = msg.frame
            size = image_size(frame.image)
            features = {side: compute_features(hand.image_points, hand.world_points,
                                               side, self.mirrored, size)
                        for side, hand in frame.hands.items()}
            scores = {side: self.model.predict(feat, frame.hands[side].world_points)
                      for side, feat in features.items()}
            self.out.put(RecognizedMsg(frame, features, scores,
                                       {**msg.times, "recognized": time.perf_counter()}))
