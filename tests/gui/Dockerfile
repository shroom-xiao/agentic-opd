FROM python:3.11-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends imagemagick xdotool xvfb \
    && rm -rf /var/lib/apt/lists/*
ENV DISPLAY=:99
COPY gui_tool.py /usr/local/bin/gui_tool.py
