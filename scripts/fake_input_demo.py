"""Keyboard instead of hands: test the output layer without any vision.

A small window reads which keys are held right now and turns them into a
GamepadState 60 times per second, which goes to the chosen output.

Run:  uv run python scripts/fake_input_demo.py [--output console|evdev|vgamepad|auto]
      (default: console; auto = the virtual pad of this OS)
Keep the window focused. Quit with Esc or by closing the window.

Keys:
  left stick  W A S D        right stick  arrow keys
  A B X Y     J K U I        D-pad        T G F H (up down left right)
  LB RB       Q E            LT RT        Z C
"""

import argparse
import math

import pygame

from gamepad.messages import Button, GamepadState, Stick
from gamepad.output import OUTPUT_NAMES, create_output

OUTPUT_HZ = 60

BUTTON_KEYS = {
    pygame.K_j: Button.A,
    pygame.K_k: Button.B,
    pygame.K_u: Button.X,
    pygame.K_i: Button.Y,
    pygame.K_q: Button.LB,
    pygame.K_e: Button.RB,
    pygame.K_z: Button.LT,
    pygame.K_c: Button.RT,
    pygame.K_t: Button.DPAD_UP,
    pygame.K_g: Button.DPAD_DOWN,
    pygame.K_f: Button.DPAD_LEFT,
    pygame.K_h: Button.DPAD_RIGHT,
}


def stick_from_keys(keys, up: int, down: int, left: int, right: int) -> Stick:
    x = float(keys[right]) - float(keys[left])
    y = float(keys[up]) - float(keys[down])
    # A real stick moves inside a circle: the diagonal (1, 1) would have
    # length 1.41, so scale it back to length 1.
    length = math.hypot(x, y)
    if length > 1.0:
        x, y = x / length, y / length
    return (x, y)


def read_state() -> GamepadState:
    # get_pressed() answers "which keys are held right now" (state),
    # not "which key was just pressed" (event).
    keys = pygame.key.get_pressed()
    return GamepadState(
        left_stick=stick_from_keys(keys, pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d),
        right_stick=stick_from_keys(keys, pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT),
        pressed=frozenset(button for key, button in BUTTON_KEYS.items() if keys[key]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", choices=OUTPUT_NAMES, default="console")
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((420, 230))
    pygame.display.set_caption("Fake gamepad input (Esc to quit)")
    font = pygame.font.SysFont(None, 22)
    lines = [line.strip() for line in __doc__.split("Keys:")[1].strip().splitlines()]
    lines += ["", "Keep this window focused.", f"Output: {args.output}"]
    screen.fill((30, 30, 30))
    for i, line in enumerate(lines):
        screen.blit(font.render(line, True, (220, 220, 220)), (12, 12 + i * 24))
    pygame.display.flip()

    clock = pygame.time.Clock()
    with create_output(args.output) as output:
        running = True
        while running:
            # The event queue must be processed, otherwise the window freezes
            # and the key state is not updated.
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    running = False
            output.send(read_state())
            clock.tick(OUTPUT_HZ)  # sleep so the loop runs at a fixed 60 Hz
    pygame.quit()


if __name__ == "__main__":
    main()
