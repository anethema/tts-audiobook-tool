# Build from the repository root with docker build -f deploy/runpod/Dockerfile .
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/audiobook-venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libportaudio2 python3.12 python3.12-dev python3.12-venv sox \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/audiobook-venv

WORKDIR /opt/audiobook
COPY requirements-breeze.txt requirements-gradio.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    && python -m pip install -r requirements-breeze.txt -r requirements-gradio.txt runpod==1.10.0 filelock==3.25.2 \
    && python -m pip check

COPY tts_audiobook_tool/ tts_audiobook_tool/
RUN python -c "import ctranslate2, runpod; from tts_audiobook_tool.tts_models.breeze_model import BreezeModel; from tts_audiobook_tool.web_render import _detect_model; assert _detect_model().id == BreezeModel.INFO.id"

ENV HF_HUB_CACHE=/runpod-volume/audiobook-model-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    RUNPOD_LOG_LEVEL=INFO

CMD ["python", "-m", "tts_audiobook_tool.runpod_worker"]
