"""Control stage: turns finger scores and palm side into held buttons.

Works with any recognition model that returns a score in [0, 1] per finger.
"""

from gamepad.features import Finger, HandFeatures
from gamepad.messages import Button, GamepadState


class Hysteresis:
    """A switch with two thresholds.

    It turns on when the value rises to `on` and turns off only when it falls
    to `off` (lower than `on`). Between the two it keeps its previous state,
    so a value hovering around one threshold cannot make the button flicker.
    """

    def __init__(self, on: float, off: float) -> None:
        if off >= on:
            raise ValueError(f"off ({off}) must be below on ({on})")
        self.on, self.off = on, off
        self.state = False

    def update(self, value: float) -> bool:
        if not self.state and value >= self.on:
            self.state = True
        elif self.state and value <= self.off:
            self.state = False
        return self.state

    def reset(self) -> None:
        self.state = False


class HandController:
    """Buttons of one hand: one switch per finger plus the palm flip."""

    def __init__(self, finger_buttons: dict[Finger, Button], flip_button: Button,
                 rules_cfg: dict, palm_cfg: dict) -> None:
        self.finger_buttons = finger_buttons
        self.flip_button = flip_button
        self.fingers = {f: Hysteresis(rules_cfg["press_at"], rules_cfg["release_at"])
                        for f in finger_buttons}
        # The switch works on -facing, so "more back of the hand" = higher value.
        self.flip = Hysteresis(-palm_cfg["back_press"], -palm_cfg["back_release"])
        self.edge_zone = palm_cfg["edge_zone"]
        self.edge_on = False  # for the debug view

    def update(self, feat: HandFeatures | None, scores: dict[Finger, float]) -> set[Button]:
        if feat is None or not scores:
            # Hand lost or not calibrated: release everything. A button that
            # stays pressed while nobody controls it is worse than a missed one.
            self.reset()
            return set()
        flipped = self.flip.update(-feat.palm_facing)
        self.edge_on = abs(feat.palm_facing) < self.edge_zone
        if not self.edge_on:
            for finger, switch in self.fingers.items():
                switch.update(scores[finger])
        # When edge-on the switches are not updated: each keeps its state.
        pressed = {self.finger_buttons[f] for f, s in self.fingers.items() if s.state}
        if flipped:
            pressed.add(self.flip_button)
        return pressed

    def reset(self) -> None:
        for switch in self.fingers.values():
            switch.reset()
        self.flip.reset()
        self.edge_on = False


class GamepadController:
    """Both hands -> one GamepadState. Sticks come in the next step (3d)."""

    def __init__(self, cfg: dict) -> None:
        controls = cfg["controls"]
        self.hands = {
            side: HandController(
                finger_buttons={Finger(f): Button(b) for f, b in controls["fingers"][side].items()},
                flip_button=Button(controls["palm_flip"][side]),
                rules_cfg=cfg["rules"],
                palm_cfg=cfg["palm"],
            )
            for side in ("L", "R")
        }

    def update(self, features: dict[str, HandFeatures],
               scores: dict[str, dict[Finger, float]], timestamp: float) -> GamepadState:
        pressed: set[Button] = set()
        for side, hand in self.hands.items():
            pressed |= hand.update(features.get(side), scores.get(side, {}))
        return GamepadState(pressed=frozenset(pressed), timestamp=timestamp)
