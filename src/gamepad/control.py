"""Control stage: finger scores, palm side and palm position -> gamepad state.

Works with any recognition model that returns a score in [0, 1] per finger.
"""

import math
import statistics
from dataclasses import dataclass

from gamepad.features import Finger, HandFeatures
from gamepad.filters import OneEuroFilter
from gamepad.messages import Button, GamepadState, Stick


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


@dataclass(frozen=True)
class HandView:
    """Read-only copy of a HandController for the debug window.

    The window runs in another thread than the controller. If it read the
    controller's switches directly, it could see them in the middle of an
    update. A frozen copy made by the controller's own thread avoids that.
    """

    finger_buttons: dict[Finger, Button]
    finger_on: dict[Finger, bool]
    flip_button: Button
    flip_on: bool
    edge_on: bool


@dataclass(frozen=True)
class RingView:
    """Read-only copy of a StickMapper for the debug window (pixels)."""

    center: tuple[float, float] | None   # None: ring not placed yet
    radius: float | None
    dead_zone: float                     # fraction of the radius
    filtered_palm: tuple[float, float] | None
    place_progress: float                # 0..1 while the hand is held still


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

    def view(self) -> HandView:
        return HandView(
            finger_buttons=dict(self.finger_buttons),
            finger_on={f: s.state for f, s in self.fingers.items()},
            flip_button=self.flip_button,
            flip_on=self.flip.state,
            edge_on=self.edge_on,
        )

    def reset(self) -> None:
        for switch in self.fingers.values():
            switch.reset()
        self.flip.reset()
        self.edge_on = False


def apply_dead_zone(x: float, y: float, dead_zone: float) -> Stick:
    """Radial dead zone with rescaling.

    Inside the dead zone the stick is 0. Outside, the length is rescaled so
    it starts again from 0 at the edge of the dead zone (no jump) and reaches
    1 at the ring. The direction is kept. Lengths over 1 are cut to 1.
    """
    length = math.hypot(x, y)
    if length <= dead_zone:
        return (0.0, 0.0)
    scaled = (min(length, 1.0) - dead_zone) / (1.0 - dead_zone)
    # float(): plain Python numbers instead of numpy ones; "+ 0.0" turns -0.0 into 0.0.
    return (float(x / length * scaled) + 0.0, float(y / length * scaled) + 0.0)


class StickMapper:
    """Palm position of one hand -> stick (x, y) in [-1, 1].

    The ring does not exist at first: it is placed where the hand is held
    still for `place_hold_s` seconds with no button pressed. Until then the
    stick is 0. The ring then stays for the whole session (also when the hand
    leaves the image) until reset_ring() is called. It is never moved
    automatically during play: a hand held still away from the centre may be
    holding the stick on purpose (running forward, for example).
    """

    def __init__(self, stick_cfg: dict) -> None:
        self.radius_factor = stick_cfg["radius"]
        self.dead_zone = stick_cfg["dead_zone"]
        self.hold_s = stick_cfg["place_hold_s"]
        self.tolerance = stick_cfg["place_tolerance"]
        self.filter = OneEuroFilter(stick_cfg["min_cutoff"], stick_cfg["beta"])
        self.center: tuple[float, float] | None = None  # pixels
        self.radius: float | None = None                 # pixels
        self.filtered_palm: tuple[float, float] | None = None  # for the debug view
        self.place_progress = 0.0                        # 0..1, for the debug view
        self._stop_placing()

    def update(self, feat: HandFeatures | None, timestamp: float, idle: bool) -> Stick:
        """idle: this hand presses no button (only then may the ring be placed)."""
        if feat is None:
            # Hand lost: forget the filter state (it would smooth a jump from the
            # old position when the hand comes back), keep the ring.
            self.filter.reset()
            self.filtered_palm = None
            self._stop_placing()
            return (0.0, 0.0)
        px, py = self.filter(feat.palm_center, timestamp)
        self.filtered_palm = (float(px), float(py))
        if self.center is None:
            self._place(self.filtered_palm, feat.scale, timestamp, idle)
            return (0.0, 0.0)
        x = (px - self.center[0]) / self.radius
        y = -(py - self.center[1]) / self.radius  # image y grows down, stick y grows up
        return apply_dead_zone(x, y, self.dead_zone)

    def _place(self, palm: tuple[float, float], scale: float, t: float, idle: bool) -> None:
        anchor = self._positions[0] if self._positions else None
        moved = anchor is not None and math.dist(palm, anchor) > self.tolerance * scale
        if not idle or anchor is None or moved:
            # Start (or restart) counting from this frame.
            self._stop_placing()
            if idle:
                self._since, self._positions, self._scales = t, [palm], [scale]
            return
        self._positions.append(palm)
        self._scales.append(scale)
        self.place_progress = min((t - self._since) / self.hold_s, 1.0)
        if self.place_progress >= 1.0:
            xs, ys = zip(*self._positions)
            self.center = (statistics.fmean(xs), statistics.fmean(ys))
            self.radius = self.radius_factor * statistics.median(self._scales)
            self._stop_placing()

    def _stop_placing(self) -> None:
        self._since = 0.0
        self._positions: list[tuple[float, float]] = []
        self._scales: list[float] = []
        self.place_progress = 0.0

    def view(self) -> RingView:
        return RingView(self.center, self.radius, self.dead_zone,
                        self.filtered_palm, self.place_progress)

    def reset_ring(self) -> None:
        self.center = self.radius = None
        self._stop_placing()


class GamepadController:
    """Both hands -> one GamepadState."""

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
        self.sticks = {side: StickMapper(cfg["stick"]) for side in ("L", "R")}

    def update(self, features: dict[str, HandFeatures],
               scores: dict[str, dict[Finger, float]], timestamp: float) -> GamepadState:
        pressed: set[Button] = set()
        sticks = {}
        for side, hand in self.hands.items():
            hand_pressed = hand.update(features.get(side), scores.get(side, {}))
            pressed |= hand_pressed
            sticks[side] = self.sticks[side].update(features.get(side), timestamp,
                                                    idle=not hand_pressed)
        return GamepadState(
            left_stick=sticks.get("L", (0.0, 0.0)),
            right_stick=sticks.get("R", (0.0, 0.0)),
            pressed=frozenset(pressed),
            timestamp=timestamp,
        )

    def reset_rings(self) -> None:
        for mapper in self.sticks.values():
            mapper.reset_ring()
