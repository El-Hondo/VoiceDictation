#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${HOME}/.local/share/applications"
TARGET_FILE="${TARGET_DIR}/voice-dictation.desktop"

mkdir -p "$TARGET_DIR"

cat > "$TARGET_FILE" <<EOF
[Desktop Entry]
Name=VoiceDictation
Comment=Local Push-to-Talk Voice Dictation (Top-Bar Toggle)
Exec=${DIR}/start-tray.sh
Icon=${DIR}/icons/vd-app.svg
Terminal=false
Type=Application
Categories=Utility;AudioVideo;
StartupNotify=false
EOF

update-desktop-database "$TARGET_DIR" 2>/dev/null || true
echo "Installed desktop launcher: $TARGET_FILE"
