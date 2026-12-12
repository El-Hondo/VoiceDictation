#!/usr/bin/env python3
"""Ubuntu Top-Bar Indicator (AppIndicator3) für VoiceDictation.

- Sitzt oben in der Ubuntu-Taskleiste (ohne störende Popup-Meldungen)
- Zeigt den Live-Status über das Mikrofon-Icon:
    * Grau durchgestrichen = Aus / Gaming-Modus (Maustaste frei, 0 MB RAM)
    * Weiß + grüner Punkt  = Aktiv & bereit
    * Rot                  = Aufnahme läuft
    * Orange               = Transkribiert / lädt Modell
- Mittelklick auf das Icon (oder Menüpunkt) schaltet Diktat sofort ein/aus
"""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("AyatanaAppIndicator3", "0.1")
from gi.repository import AyatanaAppIndicator3 as AppIndicator  # type: ignore
from gi.repository import GLib, Gtk  # type: ignore

from vd_config import APP_DIR, CONFIG_PATH, GLOSSARY_PATH, load_config, save_config

ICONS_DIR = APP_DIR / "icons"
LOG_PATH = APP_DIR / "daemon.log"
VENV_PYTHON = APP_DIR / ".venv" / "bin" / "python"
DAEMON_SCRIPT = APP_DIR / "daemon.py"
LOCK_PATH = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "voicedictation-tray.lock"

MODELS = [
    ("large-v3-turbo", "large-v3-turbo (sehr genau)"),
    ("small", "small (sehr schnell)"),
]

LANGUAGES = [
    ("auto", "Auto (Deutsch / English)"),
    ("de", "Deutsch"),
    ("en", "English"),
]


class VoiceDictationTray:
    def __init__(self, start_active: bool = True) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._log_file = None
        self._state = "off"
        self._last_text = ""
        self._active_device = ""
        self._updating_ui = False

        self.indicator = AppIndicator.Indicator.new(
            "voice-dictation",
            "vd-off",
            AppIndicator.IndicatorCategory.APPLICATION_STATUS,
        )
        self.indicator.set_icon_theme_path(str(ICONS_DIR))
        self.indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
        self.indicator.set_title("VoiceDictation")

        self._build_menu()
        self._set_visual_state("off")

        if start_active:
            GLib.idle_add(self.start_daemon)

    def _build_menu(self) -> None:
        menu = Gtk.Menu()
        cfg = load_config()

        self.status_item = Gtk.MenuItem(label="Status: Aus (Maus frei)")
        self.status_item.set_sensitive(False)
        menu.append(self.status_item)

        self.last_item = Gtk.MenuItem(label="Letztes Diktat: –")
        self.last_item.set_sensitive(False)
        menu.append(self.last_item)

        menu.append(Gtk.SeparatorMenuItem())

        self.toggle_item = Gtk.MenuItem(label="▶  Diktat einschalten")
        self.toggle_item.connect("activate", self._on_toggle)
        menu.append(self.toggle_item)
        # Middle-clicking the top-bar icon toggles dictation directly!
        self.indicator.set_secondary_activate_target(self.toggle_item)

        # Direct 1-click checkbox for GPU (CUDA) vs CPU (0 MB VRAM)
        self.gpu_item = Gtk.CheckMenuItem(label="Grafikkarte nutzen (GPU / CUDA)")
        self._updating_ui = True
        self.gpu_item.set_active(str(cfg.get("whisper_device", "cpu")).lower() == "cuda")
        self._updating_ui = False
        self.gpu_item.connect("toggled", self._on_gpu_toggled)
        menu.append(self.gpu_item)

        menu.append(Gtk.SeparatorMenuItem())

        # Model switcher submenu
        model_root = Gtk.MenuItem(label="Whisper-Modell")
        model_sub = Gtk.Menu()
        current_model = cfg.get("whisper_model", "large-v3-turbo")
        self._model_items: dict[str, Gtk.RadioMenuItem] = {}
        group = None
        for model_id, label in MODELS:
            item = Gtk.RadioMenuItem.new_with_label(group, label)
            group = item.get_group()
            if model_id == current_model:
                item.set_active(True)
            item.connect("toggled", self._on_model_selected, model_id)
            model_sub.append(item)
            self._model_items[model_id] = item
        model_root.set_submenu(model_sub)
        menu.append(model_root)

        # Language submenu
        lang_root = Gtk.MenuItem(label="Sprache")
        lang_sub = Gtk.Menu()
        current_lang = str(cfg.get("whisper_language", "auto") or "auto").lower()
        lang_group = None
        for lang_id, label in LANGUAGES:
            item = Gtk.RadioMenuItem.new_with_label(lang_group, label)
            lang_group = item.get_group()
            if lang_id == current_lang:
                item.set_active(True)
            item.connect("toggled", self._on_language_selected, lang_id)
            lang_sub.append(item)
        lang_root.set_submenu(lang_sub)
        menu.append(lang_root)

        glossary_item = Gtk.MenuItem(label="Wörterbuch (glossary.txt) öffnen")
        glossary_item.connect("activate", lambda *_: self._open_file(GLOSSARY_PATH))
        menu.append(glossary_item)

        config_item = Gtk.MenuItem(label="Einstellungen (config.json) öffnen")
        config_item.connect("activate", lambda *_: self._open_file(CONFIG_PATH))
        menu.append(config_item)

        log_item = Gtk.MenuItem(label="Log (daemon.log) öffnen")
        log_item.connect("activate", lambda *_: self._open_file(LOG_PATH))
        menu.append(log_item)

        menu.append(Gtk.SeparatorMenuItem())

        quit_item = Gtk.MenuItem(label="Beenden")
        quit_item.connect("activate", self._on_quit)
        menu.append(quit_item)

        menu.show_all()
        self.indicator.set_menu(menu)

    def _open_file(self, path: Path) -> None:
        if not path.exists():
            path.touch()
        subprocess.Popen(
            ["xdg-open", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _device_display(self, cfg: dict[str, Any]) -> str:
        if self._active_device:
            return self._active_device
        return "GPU" if str(cfg.get("whisper_device", "cpu")).lower() == "cuda" else "CPU"

    def _set_visual_state(self, state: str) -> None:
        self._state = state
        cfg = load_config()
        model = cfg.get("whisper_model", "large-v3-turbo")
        dev_label = self._device_display(cfg)

        if state == "off":
            self._active_device = ""
            want_label = "GPU" if str(cfg.get("whisper_device", "cpu")).lower() == "cuda" else "CPU"
            self.indicator.set_icon_full("vd-off", "VoiceDictation Aus")
            self.status_item.set_label(f"Status: Aus (Maus frei · {want_label})")
            self.toggle_item.set_label("▶  Diktat einschalten")
        elif state == "loading":
            self.indicator.set_icon_full("vd-busy", "VoiceDictation lädt Modell")
            self.status_item.set_label(f"Status: Lädt {model} ({dev_label})…")
            self.toggle_item.set_label("⏹  Diktat ausschalten (Gaming)")
        elif state == "ready":
            self.indicator.set_icon_full("vd-ready", "VoiceDictation Bereit")
            self.status_item.set_label(f"Status: Aktiv ({model} · {dev_label})")
            self.toggle_item.set_label("⏹  Diktat ausschalten (Gaming)")
        elif state == "recording":
            self.indicator.set_icon_full("vd-recording", "Aufnahme läuft")
            self.status_item.set_label("Status: 🎙️ Aufnahme läuft…")
            self.toggle_item.set_label("⏹  Diktat ausschalten (Gaming)")
        elif state == "transcribing":
            self.indicator.set_icon_full("vd-busy", "Transkribiere")
            self.status_item.set_label(f"Status: ⏳ Transkribiere ({dev_label})…")
            self.toggle_item.set_label("⏹  Diktat ausschalten (Gaming)")
        elif state == "error":
            self._active_device = ""
            self.indicator.set_icon_full("vd-off", "VoiceDictation Fehler")
            self.status_item.set_label("Status: Fehler (siehe daemon.log)")
            self.toggle_item.set_label("▶  Diktat neu starten")

    def _set_last_text(self, text: str) -> None:
        self._last_text = text
        short = text if len(text) <= 55 else text[:52] + "…"
        self.last_item.set_label(f"Letztes: {short}")

    def _is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start_daemon(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False
            self._active_device = ""
            self._log_file = LOG_PATH.open("w", encoding="utf-8")
            self._proc = subprocess.Popen(
                [str(VENV_PYTHON), str(DAEMON_SCRIPT), "--emit-state"],
                cwd=str(APP_DIR),
                stdout=subprocess.PIPE,
                stderr=self._log_file,
                text=True,
                bufsize=1,
            )
            proc = self._proc

        self._set_visual_state("loading")
        threading.Thread(target=self._monitor_daemon, args=(proc,), daemon=True).start()
        return False

    def stop_daemon(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            log_file = self._log_file
            self._log_file = None

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)

        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass

        self._set_visual_state("off")

    def _monitor_daemon(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("@@STATE:"):
                    st = line.split(":", 1)[1].strip()
                    GLib.idle_add(self._on_daemon_state, proc, st)
                elif line.startswith("@@DEVICE:"):
                    dev_lbl = line.split(":", 1)[1].strip()
                    GLib.idle_add(self._on_daemon_device, proc, dev_lbl)
                elif line.startswith("@@LAST:"):
                    txt = line.split(":", 1)[1].strip()
                    GLib.idle_add(self._set_last_text, txt)
        finally:
            rc = proc.wait()
            GLib.idle_add(self._on_daemon_exit, proc, rc)

    def _on_daemon_state(self, proc: subprocess.Popen[str], state: str) -> bool:
        with self._lock:
            if self._proc is not proc:
                return False
        self._set_visual_state(state)
        return False

    def _on_daemon_device(self, proc: subprocess.Popen[str], dev_lbl: str) -> bool:
        with self._lock:
            if self._proc is not proc:
                return False
        self._active_device = dev_lbl
        self._set_visual_state(self._state)
        return False

    def _on_daemon_exit(self, proc: subprocess.Popen[str], rc: int) -> bool:
        with self._lock:
            if self._proc is not proc:
                return False
            self._proc = None
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None
        if rc != 0:
            self._set_visual_state("error")
        else:
            self._set_visual_state("off")
        return False

    def _on_toggle(self, _item: Gtk.MenuItem) -> None:
        if self._is_running():
            self.stop_daemon()
        else:
            self.start_daemon()

    def _on_gpu_toggled(self, item: Gtk.CheckMenuItem) -> None:
        if self._updating_ui:
            return
        new_device = "cuda" if item.get_active() else "cpu"
        cfg = load_config()
        if str(cfg.get("whisper_device", "cpu")).lower() == new_device:
            return
        cfg["whisper_device"] = new_device
        save_config(cfg)
        if self._is_running():
            self.stop_daemon()
            self.start_daemon()
        else:
            self._set_visual_state("off")

    def _on_language_selected(self, item: Gtk.RadioMenuItem, lang_id: str) -> None:
        if self._updating_ui or not item.get_active():
            return
        cfg = load_config()
        if str(cfg.get("whisper_language", "auto")).lower() == lang_id:
            return
        cfg["whisper_language"] = lang_id
        save_config(cfg)
        if self._is_running():
            self.stop_daemon()
            self.start_daemon()

    def _on_model_selected(self, item: Gtk.RadioMenuItem, model_id: str) -> None:
        if self._updating_ui or not item.get_active():
            return
        cfg = load_config()
        if cfg.get("whisper_model") == model_id:
            return
        cfg["whisper_model"] = model_id
        cfg["whisper_beam_size"] = 1 if model_id == "large-v3-turbo" else 2
        save_config(cfg)
        if self._is_running():
            self.stop_daemon()
            self.start_daemon()
        else:
            self._set_visual_state("off")

    def _on_quit(self, _item: Gtk.MenuItem) -> None:
        self.stop_daemon()
        Gtk.main_quit()


def main() -> int:
    parser = argparse.ArgumentParser(description="VoiceDictation Top-Bar Indicator")
    parser.add_argument("--off", action="store_true", help="Im ausgeschalteten Zustand starten")
    args = parser.parse_args()

    # Single-instance lock so clicking the starter twice never creates duplicate icons.
    lock_fd = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("VoiceDictation läuft bereits in der oberen Leiste.", file=sys.stderr)
        return 0

    tray = VoiceDictationTray(start_active=not args.off)

    def _sig_handler(*_a: Any) -> bool:
        tray.stop_daemon()
        Gtk.main_quit()
        return False

    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, _sig_handler)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, _sig_handler)

    Gtk.main()
    lock_fd.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
