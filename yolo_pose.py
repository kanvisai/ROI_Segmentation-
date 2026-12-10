"""YOLO-pose: solo persona y manos. No propone objetos."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from tipos import PersonaCruda


def pesos_pose_por_defecto() -> Path:
    """Pesos de YOLO-pose. `ZEROSHOT_POSE_WEIGHTS` tiene prioridad."""
    entorno = os.environ.get("ZEROSHOT_POSE_WEIGHTS")
    if entorno:
        return Path(entorno)
    raiz = Path(__file__).resolve().parent
    for candidato in (
        raiz / "pesos" / "yolo26n-pose.pt",
        raiz / "old_version" / "pesos" / "yolo26n-pose.pt",
    ):
        if candidato.is_file():
            return candidato
    return raiz / "pesos" / "yolo26n-pose.pt"


def detectar_personas(
    frames: list[np.ndarray],
    pesos: str | Path,
    dispositivo: str = "cpu",
    conf: float = 0.25,
    imgsz: int = 640,
) -> list[list[PersonaCruda]]:
    from memoria import liberar_cuda
    from ultralytics import YOLO

    modelo = YOLO(str(pesos))
    salida: list[list[PersonaCruda]] = []
    try:
        return _predecir(modelo, frames, dispositivo, conf, imgsz, salida)
    finally:
        del modelo
        liberar_cuda()


def _predecir(modelo, frames, dispositivo, conf, imgsz, salida):
    for frame in frames:
        resultado = modelo.predict(
            frame, conf=conf, imgsz=imgsz, device=dispositivo, verbose=False
        )[0]
        cajas = resultado.boxes
        personas: list[PersonaCruda] = []
        if cajas is None or len(cajas) == 0:
            salida.append(personas)
            continue
        kps = None
        if resultado.keypoints is not None and resultado.keypoints.data is not None:
            kps = resultado.keypoints.data.cpu().numpy()
        xyxy = cajas.xyxy.cpu().numpy()
        confs = cajas.conf.cpu().numpy() if cajas.conf is not None else np.ones(len(xyxy))
        for i, caja in enumerate(xyxy):
            if kps is None or i >= len(kps):
                continue
            x1, y1, x2, y2 = (int(v) for v in caja.tolist())
            personas.append(
                PersonaCruda(
                    caja=(x1, y1, x2, y2),
                    keypoints=np.asarray(kps[i], dtype=np.float32),
                    confianza=float(confs[i]),
                )
            )
        salida.append(personas)
        del resultado
    return salida
