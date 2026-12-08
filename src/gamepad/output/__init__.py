"""Gamepad outputs. Use create_output() to get one by name."""

import platform

from gamepad.output.base import GamepadOutput

OUTPUT_NAMES = ("auto", "console", "evdev", "vgamepad")


def create_output(name: str = "auto") -> GamepadOutput:
    """Create an output by name. "auto" picks the virtual pad of this OS.

    Imports happen inside the function on purpose: evdev exists only on
    Linux and vgamepad only on Windows, so importing both at the top of
    the file would crash on either system.
    """
    if name == "auto":
        name = "vgamepad" if platform.system() == "Windows" else "evdev"
    if name == "console":
        from gamepad.output.console_out import ConsoleOutput
        return ConsoleOutput()
    if name == "evdev":
        from gamepad.output.evdev_out import EvdevOutput
        return EvdevOutput()
    if name == "vgamepad":
        from gamepad.output.vgamepad_out import VgamepadOutput
        return VgamepadOutput()
    raise ValueError(f"Unknown output {name!r}, expected one of {OUTPUT_NAMES}")
