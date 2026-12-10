"""Fase 5. Publica agarre solo cuando el track está confirmado."""

from __future__ import annotations

import numpy as np

from tipos import FramePose, Pista


def decidir(frames: list[FramePose], pistas: list[Pista], segmentacion_ok: bool) -> dict:
    utiles = [p for p in pistas if p.estado == "confirmada"]
    ocupacion: dict[int, dict[str, Pista]] = {}
    for pista in utiles:
        for obs in pista.vistas():
            ocupacion.setdefault(obs.frame, {})[obs.lado] = pista

    por_frame = []
    for frame in frames:
        presentes = ocupacion.get(frame.frame, {})
        manos = {}
        for lado, mano in frame.manos.items():
            pista = presentes.get(lado)
            if not segmentacion_ok:
                estado = "no_fiable"
            elif mano.abierta and pista is None:
                estado = "vacia"
            elif pista is not None:
                estado = "sujeta"
            else:
                estado = "vacia"
            manos[lado] = {
                "estado": estado,
                "track_id": None if pista is None else pista.id,
                "abierta": mano.abierta,
            }
        por_frame.append(
            {
                "frame": frame.frame,
                "t": frame.t,
                "manos": manos,
                "tracks": sorted({p.id for p in presentes.values()}),
            }
        )

    resumen = {"izquierda": _resumen_lado("izquierda", frames, utiles, segmentacion_ok),
               "derecha": _resumen_lado("derecha", frames, utiles, segmentacion_ok)}
    ultimo = frames[-1].frame if frames else -1
    sigue = any(
        obs.frame == ultimo and not obs.predicho
        for pista in utiles
        for obs in pista.observaciones
    )
    return {
        "manos": resumen,
        "hubo_objeto": bool(utiles) and segmentacion_ok,
        "sigue_al_final": bool(sigue) and segmentacion_ok,
        "por_frame": por_frame,
    }


def _resumen_lado(lado: str, frames, pistas, segmentacion_ok: bool) -> dict:
    vistas = [frame.manos[lado] for frame in frames if lado in frame.manos]
    if not segmentacion_ok and vistas:
        return {"estado": "no_fiable", "track_id": None, "confianza": 0.0, "motivo": "segmentacion"}
    if not vistas:
        return {"estado": "no_visible", "track_id": None, "confianza": 0.0, "motivo": "sin_muneca"}
    propias = [p for p in pistas if any(obs.lado == lado for obs in p.vistas())]
    if propias:
        pista = max(propias, key=lambda p: (_confianza(p), p.aciertos))
        return {
            "estado": "sujeta",
            "track_id": pista.id,
            "confianza": _confianza(pista),
            "motivo": "track_confirmado",
        }
    if all(mano.abierta for mano in vistas):
        return {"estado": "vacia", "track_id": None, "confianza": 1.0, "motivo": "mano_abierta"}
    return {"estado": "vacia", "track_id": None, "confianza": 1.0, "motivo": "sin_objeto"}


def _confianza(pista: Pista) -> float:
    vistas = pista.vistas()
    if not vistas:
        return 0.0
    contacto = float(np.mean([obs.contacto for obs in vistas]))
    if pista.co_movimiento is None:
        return contacto
    movimiento = float(np.clip(pista.co_movimiento, 0.0, 1.0))
    return 0.6 * contacto + 0.4 * movimiento
