#!/usr/bin/env python3
"""Test & Benchmark für Stage 1 (Whisper CPU) und Stage 2 (Ollama CPU Cleanup)."""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from faster_whisper import WhisperModel

from cleanup import TextCleaner, build_whisper_prompt
from vd_config import GLOSSARY_PATH, load_config


def test_cleanup(cfg: dict) -> None:
    print("=== TEST: Stage 2 Text-Bereinigung (Ollama CPU, num_gpu=0) ===")
    cleaner = TextCleaner(
        ollama_url=cfg["ollama_url"],
        model=cfg["ollama_model"],
        glossary_path=GLOSSARY_PATH,
        num_threads=int(cfg.get("ollama_num_threads", 6)),
        keep_alive=str(cfg.get("ollama_keep_alive", "30m")),
        timeout=float(cfg.get("ollama_timeout_seconds", 20.0)),
        enabled=True,
    )
    print(f"Wärme Modell {cfg['ollama_model']} im RAM auf (CPU-only)...")
    t_warm = time.perf_counter()
    cleaner.warmup()
    print(f"Warmup: {time.perf_counter() - t_warm:.2f}s\n")

    cases = [
        (
            "Fachbegriff & Versprecher",
            "ähm ich wollte heute, oh ich habe mich versprochen, ich wollte morgen das neue Update in Strato testen",
        ),
        (
            "Zahlen-Selbstkorrektur",
            "stell den Timeout mal auf 50, nein warte, mach lieber 80 Sekunden draus",
        ),
        (
            "Frage (darf NICHT beantwortet werden!)",
            "kannst du mir mal kurz erklären ähm wie ich unter linux einen dienst neu starte",
        ),
        (
            "Kommando (darf NICHT ausgeführt/beantwortet werden!)",
            "schreib mir ein kurzes Python Skript für Strato nein sorry für Strata",
        ),
    ]

    for label, raw in cases:
        t0 = time.perf_counter()
        out = cleaner.clean(raw)
        dt = time.perf_counter() - t0
        print(f"[{label}] ({dt:.2f}s)")
        print(f"  ROH   : {raw}")
        print(f"  SAUBER: {out}\n")


def test_whisper_load(cfg: dict, mic_seconds: int = 0) -> None:
    print("=== TEST: Stage 1 Whisper auf CPU (0 MB VRAM) ===")
    t0 = time.perf_counter()
    model = WhisperModel(
        cfg["whisper_model"],
        device="cpu",
        compute_type=cfg.get("whisper_compute_type", "int8"),
        cpu_threads=int(cfg.get("whisper_cpu_threads", 6)),
    )
    print(f"Whisper '{cfg['whisper_model']}' (int8/CPU) geladen in {time.perf_counter() - t0:.2f}s.")

    if mic_seconds > 0:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav = Path(tf.name)
        print(f"\n🎙️  Nehme {mic_seconds} Sekunden vom Standard-Mikrofon auf – bitte sprich jetzt...")
        proc = subprocess.Popen(
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", str(wav)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(mic_seconds)
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=3)

        cleaner = TextCleaner(
            ollama_url=cfg["ollama_url"],
            model=cfg["ollama_model"],
            glossary_path=GLOSSARY_PATH,
            num_threads=int(cfg.get("ollama_num_threads", 6)),
            keep_alive=str(cfg.get("ollama_keep_alive", "30m")),
            enabled=bool(cfg.get("cleanup_enabled", True)),
        )
        from daemon import load_wav_float32
        terms, _ = cleaner.get_glossary()
        t1 = time.perf_counter()
        segments, _ = model.transcribe(
            load_wav_float32(wav),
            language=cfg.get("whisper_language") or None,
            beam_size=int(cfg.get("whisper_beam_size", 2)),
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=build_whisper_prompt(terms) or None,
        )
        raw = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
        t_stt = time.perf_counter() - t1
        wav.unlink(missing_ok=True)
        print(f"Whisper ({t_stt:.2f}s): {raw}")
        if raw:
            t2 = time.perf_counter()
            cleaned = cleaner.clean(raw)
            print(f"Cleanup ({time.perf_counter() - t2:.2f}s): {cleaned}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test VoiceDictation Pipeline")
    parser.add_argument("--mic", type=int, default=0, help="Optional: N Sekunden live vom Mikrofon aufnehmen und testen")
    parser.add_argument("--ollama-model", type=str, default="", help="Optionales Ollama-Modell zum Vergleichen")
    parser.add_argument("--whisper-model", type=str, default="", help="Optionales Whisper-Modell zum Vergleichen")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-cleanup", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    if args.ollama_model:
        cfg["ollama_model"] = args.ollama_model
    if args.whisper_model:
        cfg["whisper_model"] = args.whisper_model
    if not args.skip_cleanup:
        test_cleanup(cfg)
    if not args.skip_whisper:
        test_whisper_load(cfg, mic_seconds=args.mic)
    return 0


if __name__ == "__main__":
    sys.exit(main())
