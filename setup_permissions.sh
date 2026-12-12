#!/usr/bin/env bash
set -euo pipefail

echo "1) Füge Benutzer '$USER' dauerhaft zur Gruppe 'input' hinzu..."
sudo usermod -aG input "$USER"

echo "2) Richte dauerhafte udev-Regel ein (bleibt auch nach USB-Reconnect / KVM-Switch aktiv)..."
echo 'SUBSYSTEM=="input", KERNEL=="event*", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/99-voicedictation-input.rules >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=input

echo "3) Setze sofortige Leserechte auf alle aktuellen /dev/input/event*..."
sudo setfacl -m "u:${USER}:rw" /dev/input/event*

echo ""
echo "✅ Fertig! Leserechte sind sofort aktiv (auch ohne Abmelden und nach Maus-/Tastatur-Reconnect)."
echo "   Klicke jetzt oben in der Taskleiste auf das VoiceDictation-Symbol -> 'Diktat neu starten'."
