"""Caché de pose y máscaras para repetir filtros y tracker sin GPU."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from tipos import MascaraCruda, PersonaCruda


def codificar_mascara(mascara: np.ndarray) -> dict:
    plano = np.packbits(np.asarray(mascara, dtype=np.uint8).ravel(order="C"))
    return {
        "shape": [int(mascara.shape[0]), int(mascara.shape[1])],
        "bits": base64.b64encode(plano.tobytes()).decode("ascii"),
    }


def decodificar_mascara(datos: dict) -> np.ndarray:
    alto, ancho = (int(v) for v in datos["shape"])
    crudo = np.frombuffer(base64.b64decode(datos["bits"]), dtype=np.uint8)
    bits = np.unpackbits(crudo)[: alto * ancho]
    return bits.reshape((alto, ancho)).astype(bool)


def volcar(
    directorio: str | Path,
    clip_id: str,
    tiempos: list[float],
    personas: list[list[PersonaCruda]],
    mascaras: list[list[MascaraCruda]],
    config_hash: str,
    segmentacion_ok: bool,
) -> Path:
    destino = Path(directorio) / clip_id
    destino.mkdir(parents=True, exist_ok=True)
    carga = {
        "clip_id": clip_id,
        "config_hash": config_hash,
        "segmentacion_ok": bool(segmentacion_ok),
        "tiempos": [float(t) for t in tiempos],
        "personas": [_personas(frame) for frame in personas],
        "mascaras": [_mascaras(frame) for frame in mascaras],
    }
    ruta = destino / "observaciones.json"
    ruta.write_text(json.dumps(carga, ensure_ascii=True), encoding="utf-8")
    return ruta


def cargar(directorio: str | Path, clip_id: str):
    ruta = Path(directorio) / clip_id / "observaciones.json"
    carga = json.loads(ruta.read_text(encoding="utf-8"))
    personas = [
        [
            PersonaCruda(
                caja=tuple(int(v) for v in persona["caja"]),
                keypoints=np.asarray(persona["keypoints"], dtype=np.float32),
                confianza=float(persona["confianza"]),
            )
            for persona in frame
        ]
        for frame in carga["personas"]
    ]
    mascaras = [
        [
            MascaraCruda(
                mascara=decodificar_mascara(item["mascara"]),
                lado=item["lado"],
                origen=item["origen"],
                score=item.get("score"),
            )
            for item in frame
        ]
        for frame in carga["mascaras"]
    ]
    tiempos = [float(t) for t in carga["tiempos"]]
    return personas, mascaras, tiempos, bool(carga["segmentacion_ok"]), carga["config_hash"]


def escribir_manifiesto(ruta: str | Path, clips: list[dict]) -> None:
    """Manifiesto de clips. No contiene cajas ni clases de objeto."""
    lineas = ["clips:"]
    for clip in clips:
        lineas.append(f"  - path: {clip['path']}")
        lineas.append(f"    session_id: {clip.get('session_id', '')}")
        lineas.append(f"    split: {clip.get('split', 'dev')}")
    Path(ruta).write_text("\n".join(lineas) + "\n", encoding="utf-8")


def _personas(frame: list[PersonaCruda]) -> list[dict]:
    return [
        {
            "caja": [int(v) for v in persona.caja],
            "keypoints": np.asarray(persona.keypoints, dtype=float).tolist(),
            "confianza": float(persona.confianza),
        }
        for persona in frame
    ]


def _mascaras(frame: list[MascaraCruda]) -> list[dict]:
    return [
        {
            "lado": mascara.lado,
            "origen": mascara.origen,
            "score": None if mascara.score is None else float(mascara.score),
            "mascara": codificar_mascara(mascara.mascara),
        }
        for mascara in frame
    ]
