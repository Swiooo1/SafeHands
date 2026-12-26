#!/bin/bash
# Brings up the CAN interface of the PiPER (gs_usb adapter, 1 Mbps). Needs sudo.
# Usage: sudo bash real/piper/can_up.sh [can0]
IF="${1:-can0}"
ip link set "$IF" down 2>/dev/null
ip link set "$IF" type can bitrate 1000000
ip link set "$IF" txqueuelen 1000
ip link set "$IF" up
ip -details link show "$IF" | head -3
