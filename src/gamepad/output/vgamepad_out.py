"""Windows output: a virtual Xbox 360 controller through vgamepad + ViGEmBus.

The device exists only while this object is alive (Steam sees it appear and
disappear with the program).
"""

import vgamepad as vg

from gamepad.messages import Button, GamepadState
from gamepad.output.base import GamepadOutput

XB = vg.XUSB_BUTTON
BUTTON_CODES = {
    Button.A: XB.XUSB_GAMEPAD_A,
    Button.B: XB.XUSB_GAMEPAD_B,
    Button.X: XB.XUSB_GAMEPAD_X,
    Button.Y: XB.XUSB_GAMEPAD_Y,
    Button.LB: XB.XUSB_GAMEPAD_LEFT_SHOULDER,
    Button.RB: XB.XUSB_GAMEPAD_RIGHT_SHOULDER,
    Button.DPAD_UP: XB.XUSB_GAMEPAD_DPAD_UP,
    Button.DPAD_DOWN: XB.XUSB_GAMEPAD_DPAD_DOWN,
    Button.DPAD_LEFT: XB.XUSB_GAMEPAD_DPAD_LEFT,
    Button.DPAD_RIGHT: XB.XUSB_GAMEPAD_DPAD_RIGHT,
    Button.L3: XB.XUSB_GAMEPAD_LEFT_THUMB,
    Button.R3: XB.XUSB_GAMEPAD_RIGHT_THUMB,
    Button.START: XB.XUSB_GAMEPAD_START,
    Button.SELECT: XB.XUSB_GAMEPAD_BACK,
}


class VgamepadOutput(GamepadOutput):
    def __init__(self) -> None:
        self._pad = vg.VX360Gamepad()

    def send(self, state: GamepadState) -> None:
        pad = self._pad
        # Start from an empty report and describe the whole state: nothing
        # from the previous state can stay pressed by accident.
        pad.reset()
        for button, code in BUTTON_CODES.items():
            if button in state.pressed:
                pad.press_button(button=code)
        # XInput uses the same convention as GamepadState (y > 0 is up).
        pad.left_joystick_float(*state.left_stick)
        pad.right_joystick_float(*state.right_stick)
        pad.left_trigger_float(1.0 if Button.LT in state.pressed else 0.0)
        pad.right_trigger_float(1.0 if Button.RT in state.pressed else 0.0)
        pad.update()  # send the report to the driver

    def close(self) -> None:
        # Release everything before the device disappears.
        self._pad.reset()
        self._pad.update()
        del self._pad
