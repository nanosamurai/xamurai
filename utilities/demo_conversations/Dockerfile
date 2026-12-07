# CPU-only Kokoro-82M text-to-speech for the synthetic demo conversations.
# The image holds only dependencies. The run command mounts the generator and
# scripts at /app. See docs/demo-conversations.md.
FROM python:3.12.16-slim-trixie@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Every package, including the CPU torch wheel, is pinned by hash.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

RUN useradd --create-home --uid 10001 tts \
    && mkdir -p /home/tts/.cache/huggingface \
    && chown -R tts:tts /home/tts/.cache
USER tts

ENV HF_HOME=/home/tts/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
ENTRYPOINT ["python", "/app/generate.py"]
