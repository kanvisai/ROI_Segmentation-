# kanvis-segmentation — servicio gRPC SAM3 / ROI (spec Kanvis).
#   ./scripts/build.sh
#   docker build --target gpu -t kanvis-segmentation:gpu .
#
# Pesos YOLO y HF_TOKEN entran en runtime (volumen / env), no en la imagen.

FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    KANVIS_SEGMENTATION_LISTEN=0.0.0.0:50100 \
    KANVIS_SEGMENTATION_METRICS_PORT=9109 \
    SEGMENTATION_WORK_DIR=/tmp/kanvis-segmentation \
    HF_HOME=/cache/huggingface \
    ZEROSHOT_POSE_WEIGHTS=/weights/yolo26n-pose.pt
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*
COPY requirements-service.txt /app/requirements-service.txt
RUN pip install --no-cache-dir -r /app/requirements-service.txt

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04 AS gpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    KANVIS_SEGMENTATION_LISTEN=0.0.0.0:50100 \
    KANVIS_SEGMENTATION_METRICS_PORT=9109 \
    SEGMENTATION_WORK_DIR=/tmp/kanvis-segmentation \
    HF_HOME=/cache/huggingface \
    ZEROSHOT_POSE_WEIGHTS=/weights/yolo26n-pose.pt \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3-pip git ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python

COPY requirements.txt requirements-gpu.txt requirements-service.txt /app/
# Misma familia CUDA que el .venv (torch 2.10 + cu128).
RUN python3 -m pip install --no-cache-dir --break-system-packages \
      torch==2.10.0 torchvision==0.25.0 \
      --index-url https://download.pytorch.org/whl/cu128 \
    && python3 -m pip install --no-cache-dir --break-system-packages \
      -r /app/requirements-service.txt \
      -r /app/requirements-gpu.txt \
      "ultralytics==8.4.160" \
    && python3 -m pip uninstall -y --break-system-packages torchvision \
    && python3 -m pip install --no-cache-dir --break-system-packages \
      torchvision==0.25.0 \
      --index-url https://download.pytorch.org/whl/cu128

ARG SAM3_COMMIT=2345a4ad109ac29c569da749c91d84f10dc08c40
RUN python3 -m pip install --no-cache-dir --break-system-packages \
      "git+https://github.com/facebookresearch/sam3.git@${SAM3_COMMIT}"

COPY proto /app/proto
COPY kanvis /app/kanvis
COPY kanvis_segmentation /app/kanvis_segmentation
COPY tools /app/tools
COPY scripts /app/scripts
COPY fixtures /app/fixtures
COPY identifiers.yaml identificadores.yaml /app/
COPY alarma.py ancla_npy.py cache.py config.py decision.py dibujo.py \
     filtros.py main.py memoria.py pipeline.py pose.py prompts.py \
     segmentador.py tipos.py tracker.py yolo_pose.py /app/

RUN python3 -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. \
      proto/kanvis/segmentation/v1/segmentation.proto \
    && mkdir -p /weights /cache/huggingface /tmp/kanvis-segmentation

EXPOSE 50100 9109
CMD ["python3", "-m", "kanvis_segmentation.server"]

FROM base AS cpu
COPY requirements.txt requirements-gpu.txt /app/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/requirements.txt -r /app/requirements-service.txt \
      -r /app/requirements-gpu.txt "ultralytics==8.4.160" \
    && pip uninstall -y torchvision \
    && pip install --no-cache-dir torchvision --index-url https://download.pytorch.org/whl/cpu

ARG SAM3_COMMIT=2345a4ad109ac29c569da749c91d84f10dc08c40
RUN pip install --no-cache-dir \
      "git+https://github.com/facebookresearch/sam3.git@${SAM3_COMMIT}"

COPY proto /app/proto
COPY kanvis /app/kanvis
COPY kanvis_segmentation /app/kanvis_segmentation
COPY tools /app/tools
COPY scripts /app/scripts
COPY fixtures /app/fixtures
COPY identifiers.yaml identificadores.yaml /app/
COPY alarma.py ancla_npy.py cache.py config.py decision.py dibujo.py \
     filtros.py main.py memoria.py pipeline.py pose.py prompts.py \
     segmentador.py tipos.py tracker.py yolo_pose.py /app/

RUN python3 -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. \
      proto/kanvis/segmentation/v1/segmentation.proto \
    && mkdir -p /weights /cache/huggingface /tmp/kanvis-segmentation

EXPOSE 50100 9109
CMD ["python3", "-m", "kanvis_segmentation.server"]
