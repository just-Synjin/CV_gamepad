"""Linux output: a virtual Xbox 360 pad through the kernel's uinput module.

The device copies what the real Xbox 360 driver (xpad) reports: the same
name, USB ids, buttons and axes. SDL, Steam and games then recognise it as
an Xbox controller and apply the right button layout automatically.

Needs write access to /dev/uinput.
"""

from evdev import AbsInfo, UInput, ecodes

from gamepad.messages import Button, GamepadState
from gamepad.output.base import GamepadOutput

STICK_MAX = 32767
TRIGGER_MAX = 255

# Same codes as the xpad driver. BTN_SOUTH/EAST/NORTH/WEST are aliases of
# BTN_A/B/X/Y in the kernel headers.
BUTTON_CODES = {
    Button.A: ecodes.BTN_SOUTH,
    Button.B: ecodes.BTN_EAST,
    Button.X: ecodes.BTN_NORTH,
    Button.Y: ecodes.BTN_WEST,
    Button.LB: ecodes.BTN_TL,
    Button.RB: ecodes.BTN_TR,
    Button.L3: ecodes.BTN_THUMBL,
    Button.R3: ecodes.BTN_THUMBR,
    Button.START: ecodes.BTN_START,
    Button.SELECT: ecodes.BTN_SELECT,
}
# Not used, but a real Xbox pad has the guide button; declaring it helps SDL
# recognise the device as a full gamepad.
EXTRA_KEYS = [ecodes.BTN_MODE]


def _stick_axis(value: float) -> int:
    return round(value * STICK_MAX)


class EvdevOutput(GamepadOutput):
    def __init__(self) -> None:
        # fuzz=16, flat=128: small noise filter and centre dead zone, as xpad.
        stick = AbsInfo(value=0, min=-STICK_MAX - 1, max=STICK_MAX, fuzz=16, flat=128, resolution=0)
        trigger = AbsInfo(value=0, min=0, max=TRIGGER_MAX, fuzz=0, flat=0, resolution=0)
        hat = AbsInfo(value=0, min=-1, max=1, fuzz=0, flat=0, resolution=0)
        capabilities = {
            ecodes.EV_KEY: list(BUTTON_CODES.values()) + EXTRA_KEYS,
            ecodes.EV_ABS: [
                (ecodes.ABS_X, stick), (ecodes.ABS_Y, stick),
                (ecodes.ABS_RX, stick), (ecodes.ABS_RY, stick),
                (ecodes.ABS_Z, trigger), (ecodes.ABS_RZ, trigger),
                (ecodes.ABS_HAT0X, hat), (ecodes.ABS_HAT0Y, hat),
            ],
        }
        try:
            self._device = UInput(
                capabilities,
                name="Microsoft X-Box 360 pad",
                vendor=0x045E,   # Microsoft
                product=0x028E,  # Xbox 360 Controller
                version=0x0114,
                bustype=ecodes.BUS_USB,
            )
        except PermissionError as e:
            raise PermissionError(
                "No write access to /dev/uinput. Install Steam's udev rules "
                "(package steam-devices) or add a udev rule giving your user "
                "access, then log out and back in."
            ) from e

    def send(self, state: GamepadState) -> None:
        dev = self._device
        pressed = state.pressed
        for button, code in BUTTON_CODES.items():
            dev.write(ecodes.EV_KEY, code, int(button in pressed))

        lx, ly = state.left_stick
        rx, ry = state.right_stick
        # In Linux, Y grows downwards, so "up" (+1 in GamepadState) is negative.
        dev.write(ecodes.EV_ABS, ecodes.ABS_X, _stick_axis(lx))
        dev.write(ecodes.EV_ABS, ecodes.ABS_Y, _stick_axis(-ly))
        dev.write(ecodes.EV_ABS, ecodes.ABS_RX, _stick_axis(rx))
        dev.write(ecodes.EV_ABS, ecodes.ABS_RY, _stick_axis(-ry))

        dev.write(ecodes.EV_ABS, ecodes.ABS_Z, TRIGGER_MAX if Button.LT in pressed else 0)
        dev.write(ecodes.EV_ABS, ecodes.ABS_RZ, TRIGGER_MAX if Button.RT in pressed else 0)

        # D-pad is a "hat": one axis per direction pair, -1 / 0 / +1.
        hat_x = (Button.DPAD_RIGHT in pressed) - (Button.DPAD_LEFT in pressed)
        hat_y = (Button.DPAD_DOWN in pressed) - (Button.DPAD_UP in pressed)
        dev.write(ecodes.EV_ABS, ecodes.ABS_HAT0X, hat_x)
        dev.write(ecodes.EV_ABS, ecodes.ABS_HAT0Y, hat_y)

        # SYN_REPORT: "this group of changes is one moment", apply it at once.
        # The kernel itself drops values that did not change.
        dev.syn()

    def close(self) -> None:
        self._device.close()
