# VoiceDictation

![Platform: Linux (Wayland)](https://img.shields.io/badge/platform-Linux%20%28Wayland%29-informational)
![Python: 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![AI-Assisted](https://img.shields.io/badge/built%20with-AI%20assistance-6f42c1)

A fast, 100% local push-to-talk voice dictation tool for **Linux (Ubuntu GNOME / Wayland)**. Hold a mouse side button (or keyboard hotkey), speak, release — and the transcribed text is pasted straight into whatever window has focus, including browsers, Electron/WebKit apps, editors, and terminal emulators.

---

## Features

- **System-wide Push-to-Talk (or Toggle) on Wayland** — Triggered via a configurable mouse button (e.g. `BTN_SIDE` / `BTN_EXTRA`) and/or a keyboard hotkey (default `KEY_F9`) using Linux `evdev`.
- **Mouse-Button Swallowing** — Optionally grabs the mouse device and forwards all motion/clicks via a virtual `UInput` mouse while intercepting the trigger button, so pressing a thumb button won't trigger "Browser Back/Forward".
- **USB Hot-Plug Auto-Reconnect** — Automatically re-attaches mouse and keyboard devices after USB hub resets, monitor standby, or KVM switches.
- **Local `faster-whisper` on CPU or CUDA GPU** — Switch between **CPU** (`int8`, 0 MB VRAM) and **GPU** (`cuda`, `int8_float16`) with one click in the top bar. On multi-GPU systems, `"auto"` picks the GPU with the most free VRAM and falls back cleanly to CPU if VRAM is full.
- **Auto German/English or Fixed Language** — Detect German vs. English per utterance (restricted to DE/EN to avoid false languages) or lock to a single language from the tray menu.
- **Native Ubuntu Top-Bar Indicator** — Live color-coded microphone icon (`grey` = off/gaming mode, `green` = ready, `red` = recording, `amber` = loading/transcribing). Middle-click toggles dictation on/off instantly so your mouse button stays free for games.
- **Universal Paste (GUI + Terminals)** — Uses `wl-copy` (both clipboard and primary selection) + virtual `Shift+Insert`, so pasting works in terminals (e.g. Ptyxis, GNOME Terminal) as well as GUI apps.
- **Custom Vocabulary (`glossary.txt`)** — Supply domain terms as Whisper spelling hints and deterministic `wrong -> right` post-replacements (reloaded on every dictation, no restart required).
- **Optional Local LLM Text Cleanup** — Can optionally pass transcripts through a local CPU-only Ollama model (`num_gpu: 0`) to remove filler words and resolve self-corrections.
- **Optional OpenAI-Compatible STT HTTP API** — Exposes `/v1/audio/transcriptions` (plus `/health` and `/v1/models`) so other local apps or browser tools can reuse the already-loaded Whisper model.

---

## Requirements

- **OS / Display Server:** Linux with Wayland (tested on Ubuntu GNOME + PipeWire)
- **System packages:**
  ```bash
  sudo apt install python3-venv python3-gi gir1.2-ayatanaappindicator3-0.1 \
                   wl-clipboard pipewire-bin ffmpeg acl
  ```
- **Python:** 3.12+ (recommended via [`uv`](https://docs.astral.sh/uv/) or `python3 -m venv`)
- **Optional GPU acceleration:** NVIDIA driver + CUDA 12 runtime libraries (`libcublas.so.12`)
- **Optional text cleanup:** Local [Ollama](https://ollama.com/) instance

---

## Quick Start

### 1. Clone and install Python dependencies

```bash
git clone <your-repo-url> VoiceDictation
cd VoiceDictation

# With uv (recommended)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Or with standard venv + pip
# python3 -m venv .venv
# .venv/bin/pip install -r requirements.txt
```

### 2. Grant input device permissions (one-time)

Global hotkeys and mouse buttons under Wayland require read access to `/dev/input/event*`:

```bash
bash setup_permissions.sh
```

This adds your user to the `input` group, installs a `udev` `TAG+="uaccess"` rule so USB reconnects keep permissions automatically, and applies immediate ACLs so you don't need to log out first.

### 3. Run VoiceDictation

- **With the Ubuntu top-bar indicator (recommended):**
  ```bash
  ./start-tray.sh
  ```
  To add **VoiceDictation** to your Ubuntu application menu / Dock:
  ```bash
  ./install-desktop.sh
  ```
- **Headless / terminal only:**
  ```bash
  ./start.sh
  ```

On first run, `config.json` and `glossary.txt` are automatically created from `config.example.json` and `glossary.example.txt`.

---

## Top-Bar Indicator Controls

| Action | Behavior |
| :--- | :--- |
| **Middle-click icon** | Toggle dictation **ON / OFF** (stops the daemon completely and frees the mouse button & RAM/VRAM) |
| **Left-click icon** | Open menu: Toggle ON/OFF, **GPU / CUDA checkbox**, Whisper model (`large-v3-turbo` / `small`), Language (`Auto DE/EN`, `Deutsch`, `English`), open `glossary.txt` / `config.json` / `daemon.log` |

Icon states:
- **Grey (crossed out):** Off / Gaming mode
- **White + green dot:** Active and listening
- **Red:** Recording
- **Amber:** Loading model or transcribing

---

## Configuration

Edit `config.json` (or open it from the top-bar menu). Key options:

| Key | Default (`config.example.json`) | Description |
| :--- | :--- | :--- |
| `mouse_button` | `"BTN_SIDE"` | `evdev` button name (`BTN_SIDE`, `BTN_EXTRA`, etc.) or `""` to disable |
| `keyboard_hotkey` | `"KEY_F9"` | Alternative keyboard key or `""` to disable |
| `mode` | `"push_to_talk"` | `"push_to_talk"` or `"toggle"` |
| `swallow_mouse_button` | `true` | Intercept trigger mouse button so apps don't receive Back/Forward |
| `whisper_model` | `"large-v3-turbo"` | Any `faster-whisper` model (`small`, `medium`, `large-v3-turbo`, ...) |
| `whisper_device` | `"cpu"` | `"cpu"` (0 MB VRAM) or `"cuda"` (GPU) |
| `whisper_cuda_device_index` | `"auto"` | `"auto"` (picks GPU with most free VRAM) or integer GPU index (`0`, `1`, ...) |
| `whisper_language` | `"auto"` | `"auto"` (DE/EN detection), `"de"`, `"en"`, or any Whisper language code |
| `paste_shortcut` | `"shift_insert"` | `"shift_insert"` (terminals + GUI), `"ctrl_v"`, or `"ctrl_shift_v"` |
| `cleanup_enabled` | `false` | Optional Stage-2 cleanup via local Ollama (`num_gpu: 0`) |
| `stt_api_enabled` | `false` | Enable OpenAI-compatible HTTP endpoint on `stt_api_host:stt_api_port` |

### Models (Whisper & optional Ollama cleanup)

No model weights are bundled in this repository:

- **Whisper speech-to-text models (`faster-whisper`)** are **downloaded automatically** from Hugging Face on first use and cached locally (`~/.cache/huggingface/hub/`), then loaded offline. Simply set `"whisper_model"` in `config.json` (e.g. `"large-v3-turbo"`, `"small"`, `"medium"`, or any compatible `faster-whisper` model ID) or switch models via the top-bar menu.
- **Optional Stage-2 LLM text cleanup (Ollama)** is disabled by default (`"cleanup_enabled": false`) and requires your own local [Ollama](https://ollama.com/) instance. After pulling a model in Ollama (e.g. `ollama pull qwen2.5:7b` or `qwen2.5:3b`), enable and point VoiceDictation to it in `config.json`:
  ```json
  "cleanup_enabled": true,
  "ollama_url": "http://127.0.0.1:11434",
  "ollama_model": "qwen2.5:7b",
  "ollama_num_threads": 6
  ```
  VoiceDictation calls Ollama's native `/api/chat` endpoint with `num_gpu: 0` (CPU-only, so it does not compete for GPU VRAM).

### Finding your mouse button name

If your thumb button doesn't trigger `BTN_SIDE`, stop the daemon and run:

```bash
.venv/bin/python detect_button.py
```

Press the desired button to print its exact `evdev` name (for example `BTN_EXTRA`), then set `"mouse_button"` in `config.json`.

### Optional: OpenAI-compatible HTTP STT API (serving other apps)

This is the **reverse direction**: instead of calling an external LLM, VoiceDictation can **expose its already-loaded Whisper model** as a local OpenAI-compatible speech-to-text server for other apps (such as web UIs, scripts, or custom tools).

Set `"stt_api_enabled": true` in `config.json` to enable:
- `GET /health`
- `GET /v1/models`
- `POST /v1/audio/transcriptions` (`multipart/form-data` with `file`, optional `language`, `prompt`, `response_format`)

By default it binds to `127.0.0.1:8765`. Only change `stt_api_host` to `0.0.0.0` on trusted local networks (the endpoint does not enforce authentication).

### Optional: Autostart via systemd (headless daemon)

Edit the paths in `voice-dictation.service`, then:

```bash
mkdir -p ~/.config/systemd/user
cp voice-dictation.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now voice-dictation.service
```

---

## Project Structure

```text
VoiceDictation/
├── daemon.py                 # Core evdev listener, PipeWire recorder, Whisper engine, Wayland paster & optional STT API
├── tray.py                   # Ubuntu GNOME top-bar indicator (AyatanaAppIndicator3 / GTK3)
├── cleanup.py                # Glossary handling & optional CPU-only Ollama post-processing
├── vd_config.py              # Shared config loader (auto-initializes from example templates)
├── detect_button.py          # Interactive helper to inspect evdev button/key codes
├── test_pipeline.py          # Local benchmark/test script for Whisper & optional cleanup
├── config.example.json       # Public default configuration template
├── glossary.example.txt      # Example custom vocabulary & replacements
├── icons/                    # Top-bar & launcher SVG icons
├── setup_permissions.sh      # One-time input group + udev uaccess setup
├── install-desktop.sh        # Installs ~/.local/share/applications/voice-dictation.desktop
├── start.sh / start-tray.sh  # Launch scripts
└── voice-dictation.service   # Optional systemd user service template
```

---

## Transparency & AI-Assisted Development

This project was created collaboratively with **AI coding assistance** (Google Antigravity / Gemini & Claude models) — including architecture, Python implementation, debugging on Ubuntu Wayland, and documentation — directed, tested, and iterated on real Linux hardware by the repository author.

Feel free to inspect, fork, and adapt the code; as with any tool that accesses `/dev/input`, review `daemon.py` and `setup_permissions.sh` before running them on your system.

## License

[MIT](LICENSE)
