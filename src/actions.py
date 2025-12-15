from __future__ import annotations
import os
import subprocess
import webbrowser
from dataclasses import dataclass
from pathlib import Path

@dataclass
class ActionResult:
    ok: bool
    message: str

def open_browser(url: str = "https://www.google.com") -> ActionResult:
    try:
        webbrowser.open(url)
        return ActionResult(True, f"Opened browser to {url}")
    except Exception as e:
        return ActionResult(False, f"Failed to open browser: {e}")

def open_notepad() -> ActionResult:
    try:
        subprocess.Popen(["notepad.exe"])
        return ActionResult(True, "Opened Notepad")
    except Exception as e:
        return ActionResult(False, f"Failed to open Notepad: {e}")

def open_game(exe_path: str) -> ActionResult:
    try:
        p = Path(exe_path)
        if not p.exists():
            return ActionResult(False, f"Game path does not exist: {exe_path}")
        subprocess.Popen([str(p)], cwd=str(p.parent))
        return ActionResult(True, f"Launched game: {exe_path}")
    except Exception as e:
        return ActionResult(False, f"Failed to launch game: {e}")

def mute_audio_windows(toggle: bool = True, set_to: bool | None = None) -> ActionResult:
    """
    Windows system mute via pycaw (newer versions).
    - toggle=True: flips current mute state
    - set_to=True/False: explicitly set mute (overrides toggle)
    """
    try:
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        device = AudioUtilities.GetSpeakers()  # default output device
        volume = device.EndpointVolume.QueryInterface(IAudioEndpointVolume)

        current = bool(volume.GetMute())

        if set_to is not None:
            new_state = bool(set_to)
        elif toggle:
            new_state = not current
        else:
            new_state = current

        volume.SetMute(int(new_state), None)
        return ActionResult(True, f"System mute set to {new_state} (was {current})")

    except Exception as e:
        return ActionResult(False, f"Failed to toggle mute (pycaw): {e}")


    except Exception as e:
        return ActionResult(False, f"Failed to toggle mute (pycaw): {e}")


def dispatch_action(
    label: str,
    *,
    browser_url: str = "https://www.google.com",
    game_exe_path: str = ""
) -> ActionResult:
    """
    Map command label -> action.
    """
    if label == "open_browser":
        return open_browser(browser_url)
    if label == "open_notepad":
        return open_notepad()
    if label == "open_game":
        if not game_exe_path:
            return ActionResult(False, "No game exe path configured.")
        return open_game(game_exe_path)
    if label == "mute_audio":
        return mute_audio_windows(toggle=True)
    return ActionResult(False, f"No action for label: {label}")


