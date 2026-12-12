#!/usr/bin/env python3
"""Hilfsskript: Zeigt die genauen evdev-Tastennamen beim Drücken von Maus-/Tastaturtasten."""

from __future__ import annotations

import selectors
import sys
from pathlib import Path

import evdev
from evdev import InputDevice, ecodes


def main() -> int:
    paths = sorted(evdev.list_devices())
    if not paths:
        print(
            "Keine Leserechte auf /dev/input/event*!\n"
            f"Bitte zuerst ausführen: bash {Path(__file__).resolve().parent / 'setup_permissions.sh'}",
            file=sys.stderr,
        )
        return 1

    sel = selectors.DefaultSelector()
    devs: list[InputDevice] = []
    for p in paths:
        try:
            d = InputDevice(p)
        except OSError:
            continue
        if ecodes.EV_KEY in d.capabilities():
            devs.append(d)
            sel.register(d, selectors.EVENT_READ, data=d)

    print(f"Lausche auf {len(devs)} Geräten. Drücke eine Maus- oder Tastaturtaste (Strg+C zum Beenden)...")
    try:
        while True:
            for key, _ in sel.select():
                d: InputDevice = key.data
                for ev in d.read():
                    if ev.type == ecodes.EV_KEY and ev.value == 1:
                        name = ecodes.KEY.get(ev.code) or ecodes.BTN.get(ev.code) or str(ev.code)
                        print(f"[{d.name}] code={ev.code} name={name}")
    except KeyboardInterrupt:
        print("\nBeendet.")
    finally:
        sel.close()
        for d in devs:
            d.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
