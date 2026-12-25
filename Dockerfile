FROM python:3.11-slim

WORKDIR /app

# System dependencies for Pillow (HEIC support) and PDF fonts
RUN apt-get update && apt-get install -y \
    libpng-dev \
    libjpeg-dev \
    libwebp-dev \
    fonts-dejavu-core \
    fonts-dejavu-extra \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Package + CLI `bookminer` (scanner.py kept for reference/legacy runs)
COPY pyproject.toml README.md ./
COPY bookminer/ ./bookminer/
RUN pip install --no-cache-dir --no-deps .
COPY scanner.py .

RUN mkdir -p input output logs checkpoints

# Data dirs (input/ output/ logs/ checkpoints/) and .env are taken from /app
ENV BOOKMINER_BASE_DIR=/app

ENTRYPOINT ["bookminer"]
CMD ["--help"]
