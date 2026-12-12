#!/usr/bin/env python3
"""System-wide push-to-talk voice dictation daemon for Linux (Wayland).

Features:
- Triggered by a mouse button and/or a keyboard hotkey (configurable, see config.json)
- Optional mouse-button swallowing via evdev grab + UInput passthrough (prevents "Browser Back")
- Input forwarding runs on the main thread; recording/Whisper run on a worker thread
- Local transcription with faster-whisper on CPU or CUDA GPU (auto-picks the GPU with most free VRAM)
- Auto German/English language detection or a fixed language
- Pastes into the focused window via wl-copy + virtual Shift+Insert (works in terminals and GUI apps)
- Survives USB reconnects (hot-plug re-attach of mouse/keyboard)
- Optional OpenAI-compatible HTTP endpoint (/v1/audio/transcriptions)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import evdev
import numpy as np
from evdev import InputDevice, UInput, ecodes
from faster_whisper import WhisperModel, decode_audio

from cleanup import TextCleaner, build_whisper_prompt
from vd_config import APP_DIR, CONFIG_PATH, GLOSSARY_PATH
from vd_config import load_config as _load_merged_config

VIRTUAL_MOUSE_NAME = "VoiceDictation Virtual Mouse"
VIRTUAL_KBD_NAME = "VoiceDictation Virtual Keyboard"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("voicedictation")


_EMIT_STATE = False


def emit_state(state: str, detail: str = "") -> None:
    """Emit machine-readable status line to stdout when supervised by tray.py."""
    if not _EMIT_STATE:
        return
    if detail:
        clean_detail = detail.replace("\n", " ").strip()
        print(f"@@{state}:{clean_detail}", flush=True)
    else:
        print(f"@@STATE:{state}", flush=True)


def load_config(path: Path) -> dict[str, Any]:
    return _load_merged_config(path)


def resolve_ecode(name: str | None) -> int | None:
    if not name:
        return None
    code = getattr(ecodes, name, None)
    if not isinstance(code, int):
        raise ValueError(f"Unbekannter evdev-Code in config.json: {name!r}")
    return code


def notify(title: str, body: str = "", enabled: bool = True, timeout_ms: int = 1800) -> None:
    if not enabled:
        return
    try:
        cmd = [
            "notify-send",
            "-a",
            "VoiceDictation",
            "-h",
            "string:x-canonical-private-synchronous:voicedictation",
            "-t",
            str(timeout_ms),
            title,
        ]
        if body:
            cmd.append(body)
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


class PipeWireRecorder:
    """Records 16kHz mono 16-bit PCM WAV using PipeWire's pw-record."""

    def __init__(self, audio_source: str = "") -> None:
        self.audio_source = audio_source
        self._proc: subprocess.Popen[bytes] | None = None
        self._wav_path: Path | None = None
        self._started_at: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.is_recording:
            return
        fd, tmp_name = tempfile.mkstemp(prefix="vd_", suffix=".wav")
        os.close(fd)
        self._wav_path = Path(tmp_name)

        cmd = [
            "pw-record",
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
        ]
        if self.audio_source:
            cmd.extend(["--target", self.audio_source])
        cmd.append(str(self._wav_path))

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._started_at = time.monotonic()

    def stop(self) -> tuple[Path | None, float]:
        if self._proc is None:
            return None, 0.0
        duration = time.monotonic() - self._started_at
        proc = self._proc
        wav_path = self._wav_path
        self._proc = None
        self._wav_path = None

        if proc.poll() is None:
            # SIGINT lets pw-record finalize the WAV header cleanly.
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

        return wav_path, duration


class WaylandPaster:
    """Copies text to Wayland clipboard/primary via wl-copy and pastes via persistent UInput."""

    def __init__(
        self,
        paste_delay_ms: int = 60,
        restore_clipboard: bool = False,
        paste_shortcut: str = "shift_insert",
    ) -> None:
        self.paste_delay_ms = paste_delay_ms
        self.restore_clipboard = restore_clipboard
        self.paste_shortcut = paste_shortcut.lower()
        self._kbd = UInput(
            {
                ecodes.EV_KEY: [
                    ecodes.KEY_LEFTCTRL,
                    ecodes.KEY_LEFTSHIFT,
                    ecodes.KEY_V,
                    ecodes.KEY_INSERT,
                ]
            },
            name=VIRTUAL_KBD_NAME,
        )

    def close(self) -> None:
        try:
            self._kbd.close()
        except Exception:
            pass

    def _send_combo(self, modifiers: list[int], key: int) -> None:
        for mod in modifiers:
            self._kbd.write(ecodes.EV_KEY, mod, 1)
            self._kbd.syn()
            time.sleep(0.012)
        self._kbd.write(ecodes.EV_KEY, key, 1)
        self._kbd.syn()
        time.sleep(0.02)
        self._kbd.write(ecodes.EV_KEY, key, 0)
        self._kbd.syn()
        time.sleep(0.012)
        for mod in reversed(modifiers):
            self._kbd.write(ecodes.EV_KEY, mod, 0)
            self._kbd.syn()
            time.sleep(0.012)

    def paste_text(self, text: str) -> None:
        old_clip: bytes | None = None
        if self.restore_clipboard:
            try:
                res = subprocess.run(
                    ["wl-paste", "--no-newline"],
                    capture_output=True,
                    timeout=1.0,
                )
                if res.returncode == 0:
                    old_clip = res.stdout
            except Exception:
                old_clip = None

        encoded = text.encode("utf-8")
        subprocess.run(
            ["wl-copy"],
            input=encoded,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=2.0,
        )

        # Shift+Insert pastes from PRIMARY selection in Linux terminals (e.g. Ptyxis)
        # and from CLIPBOARD in GUI apps (Strata, Chrome, Antigravity) – populate both!
        if self.paste_shortcut == "shift_insert":
            try:
                subprocess.run(
                    ["wl-copy", "--primary"],
                    input=encoded,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
            except Exception:
                pass

        time.sleep(self.paste_delay_ms / 1000.0)

        if self.paste_shortcut == "ctrl_v":
            self._send_combo([ecodes.KEY_LEFTCTRL], ecodes.KEY_V)
        elif self.paste_shortcut == "ctrl_shift_v":
            self._send_combo([ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT], ecodes.KEY_V)
        else:  # shift_insert (universal: terminals + GUI apps)
            self._send_combo([ecodes.KEY_LEFTSHIFT], ecodes.KEY_INSERT)

        if self.restore_clipboard and old_clip is not None:
            time.sleep(0.2)
            try:
                subprocess.run(
                    ["wl-copy"],
                    input=old_clip,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
            except Exception:
                pass


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read 16kHz mono s16 PCM WAV directly to float32 numpy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def pick_best_cuda_device(configured: Any = "auto") -> tuple[int, int | None]:
    """Return (gpu_index, free_mib). With 'auto', picks the GPU with the most free VRAM."""
    if isinstance(configured, int) or (isinstance(configured, str) and configured.isdigit()):
        return int(configured), None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                gpus.append((int(parts[0]), int(parts[1])))
        if gpus:
            return max(gpus, key=lambda x: x[1])
    except Exception as exc:
        logger.warning("Konnte freien VRAM per nvidia-smi nicht prüfen (%s) – nutze GPU 0.", exc)
    return 0, None


def _load_whisper_model(
    model_name: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
    device_index: int = 0,
) -> WhisperModel:
    kwargs: dict[str, Any] = {
        "device": device,
        "compute_type": compute_type,
        "cpu_threads": cpu_threads,
    }
    if device == "cuda":
        kwargs["device_index"] = device_index
    try:
        return WhisperModel(model_name, local_files_only=True, **kwargs)
    except Exception as local_exc:
        # Only retry online download if the error looks like missing cache, not CUDA OOM.
        msg = str(local_exc).lower()
        if "out of memory" in msg or "cuda" in msg:
            raise
        return WhisperModel(model_name, **kwargs)


class DictationEngine:
    """Runs recording, Whisper transcription (CPU or CUDA), optional Ollama cleanup, and Wayland paste."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.notifications = bool(cfg.get("notifications", True))
        self.min_press_seconds = float(cfg.get("min_press_seconds", 0.25))
        self.mode = str(cfg.get("mode", "push_to_talk")).lower()

        model_name = str(cfg["whisper_model"])
        self.model_name = model_name
        want_device = str(cfg.get("whisper_device", "cpu")).lower()
        cpu_threads = int(cfg.get("whisper_cpu_threads", 6))
        cpu_compute = str(cfg.get("whisper_compute_type", "int8"))
        cuda_compute = str(cfg.get("whisper_cuda_compute_type", "int8_float16"))

        t0 = time.perf_counter()
        self.active_device_label = "CPU"

        if want_device == "cuda":
            gpu_idx, free_mib = pick_best_cuda_device(cfg.get("whisper_cuda_device_index", "auto"))
            free_info = f", {free_mib} MiB frei" if free_mib is not None else ""
            logger.info(
                "Lade Whisper-Modell '%s' auf GPU %d (%s%s)...",
                model_name,
                gpu_idx,
                cuda_compute,
                free_info,
            )
            try:
                self.whisper = _load_whisper_model(
                    model_name,
                    device="cuda",
                    compute_type=cuda_compute,
                    cpu_threads=cpu_threads,
                    device_index=gpu_idx,
                )
                self.active_device_label = f"GPU {gpu_idx}"
            except Exception as exc:
                logger.warning(
                    "GPU %d konnte Whisper nicht laden (%s) – automatischer Fallback auf CPU!",
                    gpu_idx,
                    exc,
                )
                self.whisper = _load_whisper_model(
                    model_name,
                    device="cpu",
                    compute_type=cpu_compute,
                    cpu_threads=cpu_threads,
                )
                self.active_device_label = "CPU (GPU voll)"
        else:
            logger.info(
                "Lade Whisper-Modell '%s' auf CPU (%s, %d Threads) – 0 MB VRAM...",
                model_name,
                cpu_compute,
                cpu_threads,
            )
            self.whisper = _load_whisper_model(
                model_name,
                device="cpu",
                compute_type=cpu_compute,
                cpu_threads=cpu_threads,
            )
            self.active_device_label = "CPU"

        emit_state("DEVICE", self.active_device_label)
        logger.info("Whisper bereit auf %s in %.2fs.", self.active_device_label, time.perf_counter() - t0)
        if str(cfg.get("whisper_language", "auto")).lower() == "auto":
            self._language_detector()

        self.cleaner = TextCleaner(
            ollama_url=cfg.get("ollama_url", "http://127.0.0.1:11434"),
            model=cfg.get("ollama_model", "qwen2.5:3b"),
            glossary_path=GLOSSARY_PATH,
            num_threads=int(cfg.get("ollama_num_threads", 6)),
            keep_alive=str(cfg.get("ollama_keep_alive", "30m")),
            timeout=float(cfg.get("ollama_timeout_seconds", 20.0)),
            enabled=bool(cfg.get("cleanup_enabled", True)),
        )
        self.recorder = PipeWireRecorder(audio_source=str(cfg.get("audio_source", "")))
        self.paster = WaylandPaster(
            paste_delay_ms=int(cfg.get("paste_delay_ms", 60)),
            restore_clipboard=bool(cfg.get("restore_clipboard", False)),
            paste_shortcut=str(cfg.get("paste_shortcut", "shift_insert")),
        )

        self._whisper_lock = threading.Lock()
        self._stt_server: ThreadingHTTPServer | None = None
        self._events: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

        if bool(cfg.get("stt_api_enabled", False)):
            api_host = str(cfg.get("stt_api_host", "127.0.0.1"))
            api_port = int(cfg.get("stt_api_port", 8765))
            self._stt_server = start_stt_api_server(self, api_host, api_port)

        # Warm up Ollama cleanup model on CPU in background
        threading.Thread(target=self.cleaner.warmup, daemon=True).start()

    def trigger_down(self) -> None:
        self._events.put("down")

    def trigger_up(self) -> None:
        self._events.put("up")

    def shutdown(self) -> None:
        self._stop_event.set()
        self._events.put("quit")
        if self._stt_server is not None:
            try:
                self._stt_server.shutdown()
                self._stt_server.server_close()
            except Exception:
                pass
            self._stt_server = None
        if self.recorder.is_recording:
            wav_path, _ = self.recorder.stop()
            if wav_path and wav_path.exists():
                wav_path.unlink(missing_ok=True)
        self.paster.close()

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                action = self._events.get(timeout=0.5)
            except queue.Empty:
                continue

            if action == "quit":
                break

            if self.mode == "toggle":
                if action == "down":
                    if not self.recorder.is_recording:
                        self._start_recording()
                    else:
                        self._finish_and_paste()
            else:  # push_to_talk
                if action == "down":
                    if not self.recorder.is_recording:
                        self._start_recording()
                elif action == "up":
                    if self.recorder.is_recording:
                        self._finish_and_paste()

    def _language_detector(self) -> WhisperModel:
        """GPU: main model is fast enough. CPU: a second large-v3-turbo pass costs ~5s,
        so a tiny 'base' model (~0.4s, ~150 MB RAM) does the DE/EN decision instead."""
        if self.active_device_label.startswith("GPU"):
            return self.whisper
        if getattr(self, "_lang_model", None) is None:
            logger.info("Lade kleines Sprach-Erkennungsmodell 'base' (CPU)...")
            self._lang_model = _load_whisper_model(
                "base", device="cpu", compute_type="int8",
                cpu_threads=int(self.cfg.get("whisper_cpu_threads", 6)),
            )
        return self._lang_model

    def _resolve_language(self, audio: np.ndarray) -> str | None:
        """'de'/'en' = fixed. 'auto' = detect, but choose only between German and English."""
        setting = str(self.cfg.get("whisper_language", "auto") or "auto").lower()
        if setting != "auto":
            return setting
        try:
            t0 = time.perf_counter()
            _lang, _prob, all_probs = self._language_detector().detect_language(audio, vad_filter=True)
            probs = dict(all_probs)
            p_de, p_en = probs.get("de", 0.0), probs.get("en", 0.0)
            chosen = "de" if p_de >= p_en else "en"
            logger.info(
                "Sprache erkannt: %s (de=%.2f, en=%.2f, %.2fs)",
                chosen, p_de, p_en, time.perf_counter() - t0,
            )
            return chosen
        except Exception as exc:
            logger.warning("Spracherkennung fehlgeschlagen (%s) – nutze Whisper-Auto.", exc)
            return None

    def _start_recording(self) -> None:
        logger.info("🎙️  Aufnahme gestartet...")
        emit_state("recording")
        self.recorder.start()
        notify("🎙️ Aufnahme läuft…", "Sprich jetzt (Taste loslassen zum Einfügen)", self.notifications, timeout_ms=30000)

    def _finish_and_paste(self) -> None:
        wav_path, duration = self.recorder.stop()
        if not wav_path:
            emit_state("ready")
            return
        try:
            if duration < self.min_press_seconds:
                logger.info("Zu kurz gedrückt (%.2fs) – ignoriert.", duration)
                notify("VoiceDictation", "Zu kurz gedrückt – abgebrochen", self.notifications, timeout_ms=1000)
                return

            if not wav_path.exists() or wav_path.stat().st_size < 1000:
                logger.warning("Leere Audiodatei aufgenommen.")
                notify("VoiceDictation", "Kein Audio aufgenommen", self.notifications, timeout_ms=1500)
                return

            emit_state("transcribing")
            notify("⏳ Transkribiere…", f"{duration:.1f}s Aufnahme wird verarbeitet", self.notifications, timeout_ms=15000)
            t0 = time.perf_counter()
            terms, _ = self.cleaner.get_glossary()
            initial_prompt = build_whisper_prompt(terms)

            audio = load_wav_float32(wav_path)
            if audio.size < 1600:
                notify("VoiceDictation", "Kein Audio aufgenommen", self.notifications, timeout_ms=1500)
                return

            with self._whisper_lock:
                language = self._resolve_language(audio)
                segments, _info = self.whisper.transcribe(
                    audio,
                    language=language,
                    beam_size=int(cfg_val(self.cfg, "whisper_beam_size", 2)),
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt or None,
                )
                raw_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            t_whisper = time.perf_counter() - t0
            logger.info("Whisper (%.2fs für %.1fs Audio): %r", t_whisper, duration, raw_text)

            if not raw_text:
                notify("VoiceDictation", "Keine Sprache erkannt", self.notifications, timeout_ms=1500)
                return

            t1 = time.perf_counter()
            final_text = self.cleaner.clean(raw_text)
            t_clean = time.perf_counter() - t1

            if not final_text:
                return

            self.paster.paste_text(final_text)
            total = time.perf_counter() - t0
            preview = final_text if len(final_text) <= 90 else final_text[:87] + "…"
            logger.info("✅ Eingefügt (gesamt %.2fs = %.2fs STT + %.2fs Cleanup): %s", total, t_whisper, t_clean, final_text)
            emit_state("LAST", f"({total:.1f}s) {preview}")
            notify(f"✅ Eingefügt ({total:.1f}s)", preview, self.notifications, timeout_ms=2200)
        except Exception as exc:
            logger.exception("Fehler bei der Verarbeitung: %s", exc)
            notify("⚠️ VoiceDictation Fehler", str(exc)[:120], self.notifications, timeout_ms=3000)
        finally:
            emit_state("ready")
            if wav_path.exists():
                wav_path.unlink(missing_ok=True)

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str | None = None,
        prompt: str | None = None,
    ) -> tuple[str, str, float]:
        """Decode arbitrary browser audio bytes and transcribe using the loaded Whisper model."""
        suffix = Path(filename).suffix.lower()
        if not suffix or len(suffix) > 8 or not suffix[1:].isalnum():
            suffix = ".webm"

        fd, tmp_name = tempfile.mkstemp(prefix="vd_api_", suffix=suffix)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(audio_bytes)

            try:
                audio = decode_audio(str(tmp_path), sampling_rate=16000)
            except Exception:
                # Fallback to ffmpeg for edge-case browser container streams
                res = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(tmp_path),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-f",
                        "s16le",
                        "-",
                    ],
                    capture_output=True,
                    check=True,
                    timeout=30.0,
                )
                audio = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0

            duration = float(audio.size) / 16000.0
            if audio.size < 800:
                return "", (language or "de"), duration

            terms, _ = self.cleaner.get_glossary()
            glossary_prompt = build_whisper_prompt(terms)
            combined_prompt = " ".join(p for p in [prompt, glossary_prompt] if p and p.strip()).strip() or None

            req_lang: str | None = None
            if language and language.strip() and language.strip().lower() != "auto":
                req_lang = language.strip().split("-")[0].split("_")[0].lower()

            t0 = time.perf_counter()
            with self._whisper_lock:
                chosen_lang = req_lang if req_lang else self._resolve_language(audio)
                segments, info = self.whisper.transcribe(
                    audio,
                    language=chosen_lang,
                    beam_size=int(cfg_val(self.cfg, "whisper_beam_size", 2)),
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                    condition_on_previous_text=False,
                    initial_prompt=combined_prompt,
                )
                raw_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            detected_lang = chosen_lang or getattr(info, "language", "de") or "de"
            logger.info(
                "🌐 STT-API (%.2fs für %.1fs Audio, lang=%s): %r",
                time.perf_counter() - t0,
                duration,
                detected_lang,
                raw_text,
            )
            return raw_text, detected_lang, duration
        finally:
            tmp_path.unlink(missing_ok=True)


def _parse_multipart_form(content_type: str, body: bytes) -> tuple[bytes | None, str, dict[str, str]]:
    """Parse multipart/form-data without deprecated cgi module."""
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
    file_bytes: bytes | None = None
    filename = "audio.webm"
    fields: dict[str, str] = {}

    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            part_filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if name == "file" or part_filename:
                file_bytes = payload
                if part_filename:
                    filename = part_filename
            else:
                fields[name] = payload.decode("utf-8", errors="replace").strip()

    return file_bytes, filename, fields


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_stt_api_server(engine: DictationEngine, host: str, port: int) -> ThreadingHTTPServer | None:
    """Start an OpenAI-compatible Speech-to-Text HTTP server (/v1/audio/transcriptions)."""
    max_body_bytes = 25 * 1024 * 1024  # 25 MiB

    class STTHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("[stt-api] %s - " + fmt, self.address_string(), *args)

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            self._send_bytes(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/health":
                return self._send_json(
                    200,
                    {"ok": True, "model": engine.model_name, "device": engine.active_device_label},
                )
            if path in ("/v1/models", "/models"):
                models = [
                    {"id": "whisper-1", "object": "model", "owned_by": "voicedictation"},
                    {"id": engine.model_name, "object": "model", "owned_by": "voicedictation"},
                ]
                return self._send_json(200, {"object": "list", "data": models})
            return self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

        def _read_request_body(self) -> tuple[bytes | None, int, str]:
            te = self.headers.get("Transfer-Encoding", "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                total = 0
                while True:
                    size_line = self.rfile.readline(64)
                    if not size_line:
                        return None, 400, "Malformed chunked body"
                    size_str = size_line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_str, 16)
                    except ValueError:
                        return None, 400, "Invalid chunk size"
                    if chunk_size == 0:
                        # Consume trailing CRLF / optional trailer headers
                        while True:
                            trailer = self.rfile.readline(1024)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    total += chunk_size
                    if total > max_body_bytes:
                        return None, 413, "Audio file exceeds 25 MiB limit"
                    chunk = self.rfile.read(chunk_size)
                    chunks.append(chunk)
                    # Consume chunk terminating CRLF
                    self.rfile.read(2)
                return b"".join(chunks), 200, ""

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, 400, "Invalid Content-Length"
            if content_length <= 0:
                return None, 400, "Empty request body"
            if content_length > max_body_bytes:
                return None, 413, "Audio file exceeds 25 MiB limit"
            return self.rfile.read(content_length), 200, ""

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in ("/v1/audio/transcriptions", "/audio/transcriptions"):
                return self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type.lower():
                return self._send_json(400, {"error": {"message": "Expected multipart/form-data"}})

            body, err_code, err_msg = self._read_request_body()
            if body is None:
                return self._send_json(err_code, {"error": {"message": err_msg}})

            file_bytes, filename, fields = _parse_multipart_form(content_type, body)
            if not file_bytes:
                return self._send_json(400, {"error": {"message": "Missing audio 'file' field"}})

            try:
                text, lang, duration = engine.transcribe_bytes(
                    file_bytes,
                    filename=filename,
                    language=fields.get("language"),
                    prompt=fields.get("prompt"),
                )
            except Exception as exc:
                logger.exception("STT-API Fehler: %s", exc)
                return self._send_json(500, {"error": {"message": f"Transcription failed: {exc}"}})

            resp_format = fields.get("response_format", "json").lower()
            if resp_format == "text":
                return self._send_bytes(200, text.encode("utf-8"), "text/plain; charset=utf-8")
            if resp_format == "verbose_json":
                return self._send_json(
                    200,
                    {"task": "transcribe", "language": lang, "duration": round(duration, 2), "text": text},
                )
            return self._send_json(200, {"text": text})

    try:
        server = _ReusableThreadingHTTPServer((host, port), STTHandler)
    except OSError as exc:
        logger.warning("STT-API konnte auf %s:%d nicht gestartet werden (%s) – lokales Diktat läuft weiter.", host, port, exc)
        return None

    thread = threading.Thread(target=server.serve_forever, name="stt-api", daemon=True)
    thread.start()
    logger.info("🌐 STT-API aktiv auf http://%s:%d/v1/audio/transcriptions", host, port)
    return server


def cfg_val(cfg: dict[str, Any], key: str, default: Any) -> Any:
    val = cfg.get(key)
    return default if val is None else val


def discover_devices(
    mouse_code: int | None,
    kbd_code: int | None,
    swallow_mouse: bool,
    skip_paths: set[str] | None = None,
) -> tuple[list[tuple[InputDevice, UInput | None, str]], bool]:
    """Open matching mouse and keyboard evdev devices. Returns (entries, had_permission_error)."""
    entries: list[tuple[InputDevice, UInput | None, str]] = []
    perm_error = False
    skip = skip_paths or set()

    all_event_paths = sorted(str(p) for p in Path("/dev/input").glob("event*"))
    if not all_event_paths:
        return entries, perm_error

    for path in all_event_paths:
        if path in skip:
            continue
        try:
            dev = InputDevice(path)
        except PermissionError:
            perm_error = True
            continue
        except OSError:
            continue

        if dev.name in (VIRTUAL_MOUSE_NAME, VIRTUAL_KBD_NAME):
            dev.close()
            continue

        caps = dev.capabilities()
        keys = set(caps.get(ecodes.EV_KEY, []))
        has_rel = ecodes.EV_REL in caps

        is_mouse = mouse_code is not None and mouse_code in keys and has_rel
        is_kbd = kbd_code is not None and kbd_code in keys and not is_mouse

        if is_mouse:
            uinput_mirror: UInput | None = None
            if swallow_mouse:
                try:
                    uinput_mirror = UInput.from_device(dev, name=VIRTUAL_MOUSE_NAME)
                    dev.grab()
                    logger.info("Maus aktiv (Taste wird abgefangen): %s (%s)", dev.name, path)
                except Exception as exc:
                    logger.warning(
                        "Konnte Maus %s nicht exklusiv greifen (%s) – lese passiv mit.",
                        dev.name,
                        exc,
                    )
                    if uinput_mirror is not None:
                        uinput_mirror.close()
                        uinput_mirror = None
            else:
                logger.info("Maus aktiv (passiv): %s (%s)", dev.name, path)
            entries.append((dev, uinput_mirror, "mouse"))
        elif is_kbd:
            logger.info("Tastatur aktiv (passiv): %s (%s)", dev.name, path)
            entries.append((dev, None, "kbd"))
        else:
            dev.close()

    return entries, perm_error


def main() -> int:
    global _EMIT_STATE
    parser = argparse.ArgumentParser(description="VoiceDictation Daemon")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Pfad zur config.json")
    parser.add_argument("--emit-state", action="store_true", help="Statuszeilen für Tray-Icon ausgeben")
    args = parser.parse_args()
    _EMIT_STATE = bool(args.emit_state)

    cfg = load_config(args.config)
    mouse_code = resolve_ecode(cfg.get("mouse_button"))
    kbd_code = resolve_ecode(cfg.get("keyboard_hotkey"))
    swallow_mouse = bool(cfg.get("swallow_mouse_button", True))

    # Quick permission check before spending time loading Whisper
    if not evdev.list_devices():
        logger.error(
            "Keine Leserechte auf /dev/input/event*!\n"
            "Führe einmalig folgenden Befehl aus:\n"
            "  bash %s",
            APP_DIR / "setup_permissions.sh",
        )
        return 2

    emit_state("loading")
    engine = DictationEngine(cfg)

    initial_entries, perm_error = discover_devices(mouse_code, kbd_code, swallow_mouse)
    if not initial_entries:
        engine.shutdown()
        if perm_error:
            logger.error(
                "Keine Leserechte auf /dev/input/event*!\n"
                "Führe einmalig folgenden Befehl aus:\n"
                "  bash %s",
                APP_DIR / "setup_permissions.sh",
            )
            return 2
        logger.error("Keine passenden Eingabegeräte (Maus/Tastatur) gefunden.")
        return 1

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    sel = selectors.DefaultSelector()
    active: dict[str, tuple[InputDevice, UInput | None, str]] = {}

    def _register_entries(new_entries: list[tuple[InputDevice, UInput | None, str]]) -> None:
        for dev, mirror, kind in new_entries:
            active[dev.path] = (dev, mirror, kind)
            sel.register(dev, selectors.EVENT_READ, data=(dev, mirror, kind))

    def _drop_device(dev: InputDevice, mirror: UInput | None) -> None:
        try:
            sel.unregister(dev)
        except Exception:
            pass
        active.pop(dev.path, None)
        try:
            dev.ungrab()
        except Exception:
            pass
        try:
            dev.close()
        except Exception:
            pass
        if mirror is not None:
            try:
                mirror.close()
            except Exception:
                pass

    _register_entries(initial_entries)

    extra_mouse_btns = {
        ecodes.BTN_SIDE,
        ecodes.BTN_EXTRA,
        ecodes.BTN_FORWARD,
        ecodes.BTN_BACK,
        ecodes.BTN_TASK,
    }

    logger.info(
        "🚀 VoiceDictation bereit! Modus=%s | Maus=%s (abfangen=%s) | Tastatur=%s",
        cfg.get("mode", "push_to_talk"),
        cfg.get("mouse_button"),
        swallow_mouse,
        cfg.get("keyboard_hotkey"),
    )
    emit_state("ready")
    notify(
        "VoiceDictation bereit",
        f"Halte {cfg.get('mouse_button')} (Maustaste) oder {cfg.get('keyboard_hotkey')} zum Diktieren",
        bool(cfg.get("notifications", True)),
        timeout_ms=3000,
    )

    # Hot-plug tracking: automatically re-attach mouse/keyboard after USB hub/KVM/sleep reconnects.
    rescan_until: float = 0.0
    last_scan_at: float = time.monotonic()
    last_known_event_paths: set[str] = {str(p) for p in Path("/dev/input").glob("event*")}
    disconnected_notice = False

    try:
        while not stop_requested:
            now = time.monotonic()

            # Periodically check for reconnected or newly plugged-in input devices
            scan_interval = 1.5 if (not active or now < rescan_until) else 3.0
            if now - last_scan_at >= scan_interval:
                last_scan_at = now
                current_paths = {str(p) for p in Path("/dev/input").glob("event*")}
                paths_changed = current_paths != last_known_event_paths
                last_known_event_paths = current_paths

                if not active or now < rescan_until or paths_changed:
                    new_entries, _ = discover_devices(
                        mouse_code,
                        kbd_code,
                        swallow_mouse,
                        skip_paths=set(active.keys()),
                    )
                    if new_entries:
                        _register_entries(new_entries)
                        logger.info(
                            "🔄 %d Eingabegerät(e) automatisch neu verbunden (aktiv: %d).",
                            len(new_entries),
                            len(active),
                        )
                        if disconnected_notice:
                            disconnected_notice = False
                            emit_state("ready")

            if not active:
                time.sleep(0.25)
                continue

            events = sel.select(timeout=0.25)
            for key, _mask in events:
                dev, mirror, kind = key.data
                try:
                    for ev in dev.read():
                        if kind == "mouse":
                            if ev.type == ecodes.EV_KEY and ev.code == mouse_code:
                                if ev.value == 1:
                                    engine.trigger_down()
                                elif ev.value == 0:
                                    engine.trigger_up()
                                # Swallowed when mirror is active: do NOT forward this button press
                                continue
                            if ev.type == ecodes.EV_KEY and ev.value == 1 and ev.code in extra_mouse_btns:
                                seen_name = ecodes.BTN.get(ev.code) or str(ev.code)
                                logger.info(
                                    "Hinweis: Maustaste %s (code %d) erkannt, konfiguriert ist %s – "
                                    "falls du diese Taste meinst, ändere 'mouse_button' in config.json.",
                                    seen_name,
                                    ev.code,
                                    cfg.get("mouse_button"),
                                )
                            if mirror is not None:
                                mirror.write_event(ev)
                        else:  # keyboard (passive)
                            if ev.type == ecodes.EV_KEY and ev.code == kbd_code:
                                if ev.value == 1:
                                    engine.trigger_down()
                                elif ev.value == 0:
                                    engine.trigger_up()
                except OSError as exc:
                    logger.warning("Gerät getrennt (%s): %s – warte auf Wiederverbindung...", dev.name, exc)
                    _drop_device(dev, mirror)
                    # Keep rescanning frequently for 20s so hubs/mice that re-enumerate sequentially all attach.
                    rescan_until = time.monotonic() + 20.0
                    if not active and not disconnected_notice:
                        disconnected_notice = True
                        emit_state("loading")
    finally:
        logger.info("Beende VoiceDictation sauber und gebe Eingabegeräte frei...")
        for dev, mirror, _kind in list(active.values()):
            _drop_device(dev, mirror)
        sel.close()
        engine.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
