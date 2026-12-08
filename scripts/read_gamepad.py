"""Show what the operating system sees from connected gamepads.

Uses SDL's GameController layer, the same one Steam and most games use, so
buttons are reported by their Xbox names (A, B, LB ...) on Linux and Windows.
Run it in a second terminal next to fake_input_demo.py to check that the
virtual pad really works.

Run:  uv run python scripts/read_gamepad.py
Quit: Ctrl+C
"""

import os

# Read the gamepad even when this terminal is not the focused window,
# and do not open any window.
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402  (must come after the environment variables)
from pygame._sdl2 import controller  # noqa: E402

BUTTONS = {
    "A": pygame.CONTROLLER_BUTTON_A,
    "B": pygame.CONTROLLER_BUTTON_B,
    "X": pygame.CONTROLLER_BUTTON_X,
    "Y": pygame.CONTROLLER_BUTTON_Y,
    "LB": pygame.CONTROLLER_BUTTON_LEFTSHOULDER,
    "RB": pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,
    "DPAD_UP": pygame.CONTROLLER_BUTTON_DPAD_UP,
    "DPAD_DOWN": pygame.CONTROLLER_BUTTON_DPAD_DOWN,
    "DPAD_LEFT": pygame.CONTROLLER_BUTTON_DPAD_LEFT,
    "DPAD_RIGHT": pygame.CONTROLLER_BUTTON_DPAD_RIGHT,
}
AXIS_MAX = 32767


def axis(pad, code) -> float:
    return pad.get_axis(code) / AXIS_MAX


def describe(pad) -> str:
    lx, ly = axis(pad, pygame.CONTROLLER_AXIS_LEFTX), axis(pad, pygame.CONTROLLER_AXIS_LEFTY)
    rx, ry = axis(pad, pygame.CONTROLLER_AXIS_RIGHTX), axis(pad, pygame.CONTROLLER_AXIS_RIGHTY)
    lt, rt = axis(pad, pygame.CONTROLLER_AXIS_TRIGGERLEFT), axis(pad, pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
    pressed = " ".join(name for name, code in BUTTONS.items() if pad.get_button(code)) or "-"
    # SDL reports Y growing downwards; flip it so up is + like in GamepadState.
    # "+ 0.0" turns -0.0 into 0.0 so the output does not show "-0.00".
    return (f"L({lx:+.2f},{-ly + 0.0:+.2f}) R({rx:+.2f},{-ry + 0.0:+.2f}) "
            f"LT {lt:.2f} RT {rt:.2f} | {pressed}")


def main() -> None:
    pygame.init()
    controller.init()
    pads: dict[int, controller.Controller] = {}
    last: dict[int, str] = {}
    print("Waiting for gamepads... (Ctrl+C to quit)")
    clock = pygame.time.Clock()
    running = True
    try:
        while running:
            for event in pygame.event.get():
                # SDL catches Ctrl+C itself and turns it into a QUIT event.
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.CONTROLLERDEVICEADDED:
                    pad = controller.Controller(event.device_index)
                    pads[pad.as_joystick().get_instance_id()] = pad
                    print(f"+ connected: {pad.name}")
                elif event.type == pygame.CONTROLLERDEVICEREMOVED:
                    pad = pads.pop(event.instance_id, None)
                    last.pop(event.instance_id, None)
                    print(f"- disconnected: {pad.name if pad else event.instance_id}")
            for pad_id, pad in pads.items():
                text = describe(pad)
                if text != last.get(pad_id):
                    last[pad_id] = text
                    print(f"[{pad.name}] {text}", flush=True)
            clock.tick(60)
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
