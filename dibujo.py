"""Dibuja persona, palmas y máscaras, y guarda un JPEG por fotograma."""

from __future__ import annotations

from pathlib import Path

import numpy as np

COLORES = {
    "izquierda": (40, 140, 255),
    "derecha": (255, 150, 30),
}


def guardar_fotogramas(
    directorio,
    frames: list[np.ndarray],
    poses=None,
    mascaras=None,
    nombres: list[str] | None = None,
    decision: dict | None = None,
) -> Path:
    import cv2

    destino = Path(directorio) / "frames"
    destino.mkdir(parents=True, exist_ok=True)
    poses = poses or []
    mascaras = mascaras or []
    por_frame = (decision or {}).get("por_frame") or []
    for i, frame in enumerate(frames):
        imagen = np.ascontiguousarray(frame).copy()
        if i < len(mascaras):
            for cruda in mascaras[i]:
                _mascara(imagen, cruda.mascara, COLORES.get(cruda.lado, (80, 255, 80)))
        if i < len(poses):
            _pose(imagen, poses[i], por_frame[i] if i < len(por_frame) else None)
        nombre = nombres[i] if nombres and i < len(nombres) else f"frame_{i:03d}.jpg"
        cv2.imwrite(str(destino / nombre), imagen)
    return destino


def _pose(imagen, frame, info) -> None:
    """Solo el sujeto anclado (`FramePose.sujeto`); otros IDs no se dibujan."""
    import cv2

    if not getattr(frame, "sujeto", True):
        return
    if frame.caja is not None:
        x1, y1, x2, y2 = frame.caja
        cv2.rectangle(imagen, (x1, y1), (x2, y2), (0, 220, 180), 2)
    manos_info = (info or {}).get("manos") or {}
    for lado, mano in frame.manos.items():
        color = COLORES.get(lado, (80, 255, 80))
        muneca = (int(round(mano.muneca[0])), int(round(mano.muneca[1])))
        palma = (int(round(mano.palma[0])), int(round(mano.palma[1])))
        cv2.line(imagen, muneca, palma, color, 2)
        cv2.circle(imagen, palma, max(4, int(round(mano.radio_palma))), color, 2)
        estado = (manos_info.get(lado) or {}).get("estado", "")
        if mano.abierta:
            estado = "abierta"
        cv2.putText(
            imagen,
            f"{lado} {estado}".strip(),
            (palma[0] + 8, palma[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def _mascara(imagen, mascara, color) -> None:
    if mascara is None or mascara.shape[:2] != imagen.shape[:2]:
        return
    zona = mascara.astype(bool)
    if not zona.any():
        return
    tinta = np.array(color, dtype=np.float32)
    imagen[zona] = (0.55 * imagen[zona].astype(np.float32) + 0.45 * tinta).astype(np.uint8)
