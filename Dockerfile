FROM python:3.14-slim

# Install system libraries for GUI, VNC, noVNC, and build dependencies
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y \
    xvfb \
    x11vnc \
    novnc \
    fluxbox \
    dbus-x11 \
    curl \
    git \
    build-essential \
    libpq-dev \
    libxml2-dev \
    libxslt-dev \
    zlib1g-dev \
    tesseract-ocr \
    poppler-utils \
    antiword

WORKDIR /app

# Copy requirements and install python dependencies
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Install Playwright and its system dependencies (focusing on Chromium for headless/headed form execution)
RUN --mount=type=cache,target=/root/.cache/ms-playwright \
    playwright install chromium --with-deps

# Copy the rest of the application files
COPY . .

# Ensure entrypoint has execution permissions
RUN chmod +x entrypoint.sh

# Run entrypoint script
CMD ["bash", "./entrypoint.sh"]
