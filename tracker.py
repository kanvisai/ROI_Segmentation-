"""Fase 4. Un objeto anónimo sigue a la palma y conserva el id en el traspaso."""

from __future__ import annotations

import itertools

import numpy as np

from config import Config
from tipos import Candidato, FramePose, Observacion, Pista


def seguir(frames: list[FramePose], candidatos: list[list[Candidato]], cfg: Config) -> list[Pista]:
    activas: list[Pista] = []
    cerradas: list[Pista] = []
    siguiente = 1
    for frame, del_frame in zip(frames, candidatos):
        del_frame = [c for c in del_frame if c.lado in frame.manos and not frame.manos[c.lado].abierta]
        pares = _asignar(activas, del_frame, frame, cfg)
        emparejados_t = {ti for ti, _ in pares}
        emparejados_c = {ci for _, ci in pares}
        for ti, ci in pares:
            _actualizar(activas[ti], del_frame[ci], frame, cfg)
        for ci, cand in enumerate(del_frame):
            if ci in emparejados_c:
                continue
            if _duplicada(cand, activas):
                continue
            pista = Pista(
                id=siguiente,
                estado="tentativa",
                lado=cand.lado,
                offset=cand.centro - frame.manos[cand.lado].palma,
            )
            siguiente += 1
            _anotar(pista, cand, frame, predicho=False)
            pista.aciertos = 1
            activas.append(pista)
        seguir_vivas = []
        for pista in activas:
            ultima = pista.observaciones[-1] if pista.observaciones else None
            recien = (
                ultima is not None
                and ultima.frame == frame.frame
                and not ultima.predicho
            )
            if recien:
                seguir_vivas.append(pista)
                continue
            # Tentativa también costa: si no, un solo fallo mata el track antes
            # de acumular n_confirm (detecciones SAM intercaladas = mano_vacia).
            pista.fallos += 1
            if pista.fallos > cfg.coast_max:
                pista.estado = "cerrada"
                cerradas.append(pista)
                continue
            if pista.estado != "tentativa":
                pista.estado = "coasting"
            _predecir(pista, frame)
            seguir_vivas.append(pista)
        activas = seguir_vivas
    for pista in activas:
        if pista.aciertos >= cfg.n_confirm:
            pista.estado = "confirmada"
        elif pista.estado == "tentativa":
            continue
        cerradas.append(pista)
    salida = []
    for pista in cerradas:
        if pista.aciertos < cfg.n_confirm:
            continue
        pista.co_movimiento = co_movimiento(pista, cfg)
        if pista.co_movimiento is not None and pista.co_movimiento < cfg.co_motion_min:
            if not _bypass_comov_ocultacion(pista, frames, cfg):
                pista.estado = "fantasma"
                pista.motivo_fantasma = "sin_comovimiento"
                continue
        pista.estado = "confirmada"
        salida.append(pista)
    salida = _una_al_final(salida)
    salida.sort(key=lambda p: (p.vistas()[0].frame if p.vistas() else 0, p.id))
    for nuevo, pista in enumerate(salida, start=1):
        pista.id = nuevo
    return salida


def _bypass_comov_ocultacion(pista: Pista, frames: list[FramePose], cfg: Config) -> bool:
    """Keep a low-co-motion track if it looks like a short near-torso conceal."""
    vistas = pista.vistas()
    if not vistas or len(vistas) > int(cfg.co_motion_bypass_nvis):
        return False
    ultima = vistas[-1]
    frame = next((f for f in frames if f.frame == ultima.frame), None)
    if frame is None or frame.torso is None or frame.altura <= 1.0:
        return False
    dist = float(
        np.hypot(ultima.centro[0] - frame.torso[0], ultima.centro[1] - frame.torso[1])
    )
    return dist <= cfg.torso_cerca_alturas * frame.altura


def co_movimiento(pista: Pista, cfg: Config) -> float | None:
    vistas = pista.vistas()
    if len(vistas) < 2:
        return None
    centros = np.stack([obs.centro for obs in vistas])
    palmas = np.stack([obs.palma for obs in vistas])
    dc = np.diff(centros, axis=0)
    dp = np.diff(palmas, axis=0)
    velocidades = np.linalg.norm(dp, axis=1)
    mover = velocidades > cfg.velocidad_palma_min
    if int(mover.sum()) < cfg.pares_comov_min:
        return None
    numerador = np.sum(dc[mover] * dp[mover], axis=1)
    denominador = np.sum(dp[mover] ** 2, axis=1)
    pendientes = numerador / np.maximum(denominador, 1e-6)
    return float(np.median(pendientes))


def _asignar(pistas, candidatos, frame, cfg):
    if not pistas or not candidatos:
        return []
    costes = {}
    for ti, pista in enumerate(pistas):
        # Tentativa en coast también puede reenganchar (si no, nunca llega a n_confirm).
        for ci, cand in enumerate(candidatos):
            coste = _coste(pista, cand, frame, cfg)
            if np.isfinite(coste) and coste <= cfg.coste_max:
                costes[(ti, ci)] = coste
    if not costes:
        return []
    indices_t = sorted({ti for ti, _ in costes})
    indices_c = sorted({ci for _, ci in costes})
    mejor = None
    mejor_coste = float("inf")
    tope = min(len(indices_t), len(indices_c))
    for k in range(1, tope + 1):
        for ts in itertools.combinations(indices_t, k):
            for cs in itertools.permutations(indices_c, k):
                total = 0.0
                valido = True
                for ti, ci in zip(ts, cs):
                    coste = costes.get((ti, ci))
                    if coste is None:
                        valido = False
                        break
                    total += coste
                if not valido:
                    continue
                total += cfg.coste_max * (len(indices_t) - k)
                if total < mejor_coste:
                    mejor_coste = total
                    mejor = list(zip(ts, cs))
    return mejor or []


def _coste(pista: Pista, cand: Candidato, frame: FramePose, cfg: Config) -> float:
    mano_pista = frame.manos.get(pista.lado)
    mano_cand = frame.manos.get(cand.lado)
    if mano_pista is None or mano_cand is None:
        return float("inf")
    predicho = mano_pista.palma + pista.offset
    dist = float(np.hypot(*(cand.centro - predicho)))
    puerta = cfg.puerta_radios * mano_cand.radio_palma
    if dist > puerta:
        return float("inf")
    misma = pista.lado == cand.lado
    if not misma:
        separacion = float(np.hypot(*(mano_pista.palma - mano_cand.palma)))
        limite = cfg.traspaso_radios * max(mano_pista.radio_palma, mano_cand.radio_palma)
        if separacion > limite:
            return float("inf")
    iou = _iou(pista.observaciones[-1].caja if pista.observaciones else None, cand.caja)
    base = 0.7 * min(1.0, dist / max(puerta, 1.0)) + 0.3 * (1.0 - iou)
    if not misma:
        base += 0.15
    return base


def _actualizar(pista: Pista, cand: Candidato, frame: FramePose, cfg: Config) -> None:
    mano = frame.manos[cand.lado]
    nuevo = cand.centro - mano.palma
    pista.offset = 0.55 * pista.offset + 0.45 * nuevo
    pista.lado = cand.lado
    pista.fallos = 0
    pista.aciertos += 1
    if pista.aciertos >= cfg.n_confirm:
        pista.estado = "confirmada"
    _anotar(pista, cand, frame, predicho=False)


def _anotar(pista: Pista, cand: Candidato, frame: FramePose, predicho: bool) -> None:
    mano = frame.manos[cand.lado]
    pista.observaciones.append(
        Observacion(
            frame=frame.frame,
            t=frame.t,
            lado=cand.lado,
            centro=np.array(cand.centro, dtype=float),
            palma=np.array(mano.palma, dtype=float),
            caja=cand.caja,
            contacto=float(cand.contacto),
            origen=cand.origen,
            predicho=predicho,
            score=cand.score,
        )
    )


def _predecir(pista: Pista, frame: FramePose) -> None:
    mano = frame.manos.get(pista.lado)
    if mano is None:
        return
    centro = mano.palma + pista.offset
    pista.observaciones.append(
        Observacion(
            frame=frame.frame,
            t=frame.t,
            lado=pista.lado,
            centro=centro,
            palma=np.array(mano.palma, dtype=float),
            caja=None,
            contacto=0.0,
            origen="predicted",
            predicho=True,
        )
    )


def _duplicada(cand: Candidato, pistas: list[Pista]) -> bool:
    for pista in pistas:
        ultima = pista.observaciones[-1] if pista.observaciones else None
        if ultima is None or ultima.caja is None or ultima.predicho:
            continue
        if _iou(ultima.caja, cand.caja) >= 0.5:
            return True
    return False


def _una_al_final(pistas: list[Pista]) -> list[Pista]:
    """Como mucho un objeto visible por mano, medido en los fotogramas vistos."""
    mejores: dict[str, Pista] = {}
    for pista in pistas:
        lado = _lado_dominante(pista)
        previa = mejores.get(lado)
        if previa is None or (pista.aciertos, _contacto_medio(pista)) > (
            previa.aciertos,
            _contacto_medio(previa),
        ):
            mejores[lado] = pista
    return list(mejores.values())


def _lado_dominante(pista: Pista) -> str:
    conteo: dict[str, int] = {}
    for obs in pista.vistas():
        conteo[obs.lado] = conteo.get(obs.lado, 0) + 1
    if not conteo:
        return pista.lado
    return max(conteo, key=conteo.get)


def _contacto_medio(pista: Pista) -> float:
    vistas = pista.vistas()
    if not vistas:
        return 0.0
    return float(np.mean([obs.contacto for obs in vistas]))


def _iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union else 0.0
