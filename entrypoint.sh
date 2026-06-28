#!/bin/bash
set -e

# Clean up lock files from previous runs if container was forcefully restarted
rm -f /tmp/.X99-lock

echo "Starting Xvfb virtual display on port :99..."
Xvfb :99 -screen 0 1280x1024x24 -ac +extension GLX +render -noreset &
sleep 1

echo "Starting Fluxbox window manager..."
fluxbox &
sleep 0.5

echo "Starting x11vnc server on port 5900..."
x11vnc -forever -shared -display :99 -nopw -listen 127.0.0.1 -rfbport 5900 &
sleep 0.5

echo "Starting noVNC proxy server on port 8083..."
if [ -f /usr/share/novnc/utils/novnc_proxy ]; then
    /usr/share/novnc/utils/novnc_proxy --vnc 127.0.0.1:5900 --listen 8083 &
elif [ -f /usr/share/novnc/utils/launch.sh ]; then
    /usr/share/novnc/utils/launch.sh --vnc 127.0.0.1:5900 --listen 8083 &
else
    # Fallback to direct websockify execution if scripts are in different locations
    websockify --web /usr/share/novnc/ 8083 127.0.0.1:5900 &
fi
sleep 1

echo "Display servers initialized. Starting application worker and FastAPI backend..."

# Launch the Temporal worker in the background
python -m src.worker &

# Launch the FastAPI web server in the foreground
python -m src.main
