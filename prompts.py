"""Fase 2. Prompt geométrico para SAM 3, sin nombre de objeto."""

from __future__ import annotations

import numpy as np

from config import Config
from tipos import FramePose, ManoObs


def prompt_de_mano(mano: ManoObs, torso: tuple[float, float] | None, cfg: Config) -> dict | None:
    """Puntos positivos en la pinza y negativos en piel, antebrazo y torso."""
    if not mano.visible or mano.abierta:
        return None
    positivos = [(float(x), float(y)) for x, y in mano.puntos_agarre[1:]]
    if not positivos:
        return None
    # La muñeca y la palma no van como negativo: si lo hacen, SAM se aparta
    # de la pinza y se queda con el fondo brillante de la estantería.
    negativos = []
    if mano.codo is not None:
        medio = 0.5 * (mano.codo + mano.muneca)
        negativos.append((float(medio[0]), float(medio[1])))
        negativos.append((float(mano.codo[0]), float(mano.codo[1])))
    if torso is not None:
        negativos.append((float(torso[0]), float(torso[1])))
    lejos = mano.palma + 1.8 * mano.radio * mano.direccion
    negativos.append((float(lejos[0]), float(lejos[1])))
    centro = np.mean(np.asarray(positivos, dtype=float), axis=0)
    lado = cfg.lado_caja_radios * mano.radio_palma
    caja = (
        float(centro[0] - lado / 2.0),
        float(centro[1] - lado / 2.0),
        float(lado),
        float(lado),
    )
    puntos = positivos + negativos
    etiquetas = [1] * len(positivos) + [0] * len(negativos)
    return {
        "lado": mano.lado,
        "points": puntos,
        "point_labels": etiquetas,
        "bounding_boxes": [caja],
        "bounding_box_labels": [1],
    }


def prompts_de_frame(frame: FramePose, cfg: Config) -> list[dict]:
    if not frame.sujeto:
        return []
    salida = []
    for mano in frame.manos.values():
        prompt = prompt_de_mano(mano, frame.torso, cfg)
        if prompt is not None:
            salida.append(prompt)
    return salida


def primer_frame_por_lado(frames: list[FramePose], cfg: Config) -> dict[str, int]:
    semillas: dict[str, int] = {}
    for frame in frames:
        for prompt in prompts_de_frame(frame, cfg):
            semillas.setdefault(prompt["lado"], frame.frame)
    return semillas


def frame_ancla_por_lado(frames: list[FramePose], cfg: Config) -> dict[str, int]:
    """Fotograma en el que cada mano está más lejos del torso.

    El primer fotograma suele ser la mano junto al cuerpo. El alcance, el
    momento en que la pinza está sobre el objeto, es el que hay que puntuar.
    """
    mejor_frame: dict[str, int] = {}
    mejor_alcance: dict[str, float] = {}
    for frame in frames:
        if frame.torso is None:
            continue
        tx, ty = frame.torso
        for prompt in prompts_de_frame(frame, cfg):
            mano = frame.manos[prompt["lado"]]
            alcance = float(np.hypot(mano.muneca[0] - tx, mano.muneca[1] - ty))
            if alcance > mejor_alcance.get(prompt["lado"], -1.0):
                mejor_alcance[prompt["lado"]] = alcance
                mejor_frame[prompt["lado"]] = frame.frame
    return mejor_frame
