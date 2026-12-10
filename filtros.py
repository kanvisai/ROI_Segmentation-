"""Fase 3. Descarta piel, antebrazo, ropa y fondo sin usar una clase."""

from __future__ import annotations

import numpy as np

from config import Config
from tipos import Candidato, FramePose, MascaraCruda


def filtrar_frame(
    crudas: list[MascaraCruda],
    frame: FramePose,
    cfg: Config,
    imagen: np.ndarray | None = None,
) -> list[Candidato]:
    if not frame.sujeto:
        return []
    hist_torso = _histograma_torso(imagen, frame) if imagen is not None else None
    aceptados: list[Candidato] = []
    for cruda in crudas:
        candidato = _evaluar(cruda, frame, cfg, imagen, hist_torso)
        if candidato is not None:
            aceptados.append(candidato)
    aceptados.sort(key=lambda c: (-c.contacto, -c.area, c.lado))
    por_lado: dict[str, list[Candidato]] = {}
    for candidato in aceptados:
        grupo = por_lado.setdefault(candidato.lado, [])
        if len(grupo) < cfg.topk:
            grupo.append(candidato)
    salida = [c for grupo in por_lado.values() for c in grupo]
    salida.sort(key=lambda c: (c.lado, -c.contacto, -c.area))
    return salida


def _evaluar(cruda, frame, cfg, imagen, hist_torso) -> Candidato | None:
    mano = frame.manos.get(cruda.lado)
    if mano is None or not mano.visible or mano.abierta:
        return None
    if not deteccion_fiable(cruda, cfg):
        return None
    mascara = np.asarray(cruda.mascara, dtype=bool)
    ys, xs = np.nonzero(mascara)
    if xs.size == 0:
        return None
    area = int(xs.size)
    disco = np.pi * mano.radio_palma**2
    if area < cfg.area_min_discos * disco or area > cfg.area_max_discos * disco:
        return None
    if frame.caja is not None:
        x1, y1, x2, y2 = frame.caja
        if area > cfg.area_max_persona * max(1, (x2 - x1) * (y2 - y1)):
            return None
    dist = np.hypot(xs - mano.palma[0], ys - mano.palma[1])
    contacto = float(np.mean(dist <= mano.radio_palma))
    if contacto < cfg.contacto_min:
        return None
    antebrazo = _fraccion_antebrazo(xs, ys, mano)
    if antebrazo >= cfg.antebrazo_max:
        return None
    proy = (xs - mano.palma[0]) * mano.direccion[0] + (ys - mano.palma[1]) * mano.direccion[1]
    sobresale = bool(np.any(proy > 0.85 * mano.radio_palma))
    if contacto >= cfg.piel_contacto_min and not sobresale:
        return None
    en_cadera = _en_cadera(xs, ys, frame, cfg)
    similitud = None
    if imagen is not None and hist_torso is not None:
        similitud = _similitud(imagen, mascara, hist_torso)
        if en_cadera and similitud is not None and similitud >= cfg.ropa_sim_max:
            return None
    # Pantalón / muslo: máscara grande bajo la cadera o bajo la palma (multi_010).
    if _parece_ropa_inferior(xs, ys, mano, frame, cfg, similitud, en_cadera):
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return Candidato(
        frame=frame.frame,
        t=frame.t,
        lado=mano.lado,
        mascara=mascara,
        caja=(x1, y1, x2, y2),
        centro=np.array([float(xs.mean()), float(ys.mean())], dtype=float),
        area=area,
        contacto=contacto,
        fraccion_antebrazo=antebrazo,
        sobresale=sobresale,
        similitud_ropa=similitud,
        origen=cruda.origen,
        score=cruda.score,
    )


def deteccion_fiable(cruda: MascaraCruda, cfg: Config) -> bool:
    """Sin probabilidad de SAM 3 no hay forma de saber si supera el umbral."""
    if cfg.conf_objeto_min <= 0.0:
        return True
    return cruda.score is not None and float(cruda.score) > cfg.conf_objeto_min


def _fraccion_antebrazo(xs, ys, mano) -> float:
    if mano.codo is None:
        return 0.0
    origen = mano.codo.astype(float)
    destino = mano.muneca.astype(float)
    segmento = destino - origen
    largo2 = float(segmento @ segmento)
    if largo2 < 16.0:
        return 0.0
    ancho = 0.22 * float(np.sqrt(largo2))
    puntos = np.column_stack([xs.astype(float) - origen[0], ys.astype(float) - origen[1]])
    t = (puntos @ segmento) / largo2
    proy = np.outer(t, segmento)
    dist = np.linalg.norm(puntos - proy, axis=1)
    dentro = (t >= 0.0) & (t <= 0.92) & (dist <= ancho)
    return float(np.mean(dentro))


def _en_cadera(xs, ys, frame: FramePose, cfg: Config) -> bool:
    if not frame.caderas or frame.altura <= 1.0:
        return False
    centro = np.array([float(xs.mean()), float(ys.mean())])
    limite = cfg.cadera_fraccion_altura * frame.altura
    return any(float(np.hypot(*(centro - cadera))) <= limite for cadera in frame.caderas.values())


def _parece_ropa_inferior(
    xs,
    ys,
    mano,
    frame: FramePose,
    cfg: Config,
    similitud: float | None,
    en_cadera: bool,
) -> bool:
    """True si la máscara parece pantalón/muslo y no un objeto en la palma."""
    cy = float(ys.mean())
    cx = float(xs.mean())
    radio = max(float(mano.radio_palma), 1.0)
    dist_palma = float(np.hypot(cx - float(mano.palma[0]), cy - float(mano.palma[1])))
    # Si el centro está en el disco de la palma, es candidato a objeto.
    if dist_palma <= 1.15 * radio:
        return False
    if frame.caja is None:
        return False
    x1, y1, x2, y2 = frame.caja
    alto = max(1.0, float(y2 - y1))
    frac = (cy - y1) / alto
    bajo_palma = cy >= float(mano.palma[1]) + 0.9 * radio
    # Pantalón típico: centro en la mitad inferior, bajo la palma, color de ropa.
    if frac >= 0.55 and bajo_palma and en_cadera and similitud is not None and similitud >= 0.55:
        return True
    # Máscara enorme anclada al muslo.
    if frac >= 0.60 and bajo_palma and float(xs.size) > 4.0 * np.pi * radio**2:
        if en_cadera or (similitud is not None and similitud >= 0.55):
            return True
    return False


def _histograma_torso(imagen: np.ndarray, frame: FramePose) -> np.ndarray | None:
    if frame.caja is None:
        return None
    x1, y1, x2, y2 = frame.caja
    alto, ancho = imagen.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(ancho, x2), min(alto, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    zona = np.zeros(imagen.shape[:2], dtype=bool)
    zona[y1:y2, x1:x2] = True
    for mano in frame.manos.values():
        if mano.codo is None:
            continue
        yy, xx = np.ogrid[:alto, :ancho]
        origen = mano.codo
        destino = mano.muneca
        segmento = destino - origen
        largo2 = float(segmento @ segmento)
        if largo2 < 16.0:
            continue
        t = ((xx - origen[0]) * segmento[0] + (yy - origen[1]) * segmento[1]) / largo2
        proy_x = origen[0] + t * segmento[0]
        proy_y = origen[1] + t * segmento[1]
        dist = np.hypot(xx - proy_x, yy - proy_y)
        ancho_caps = 0.28 * float(np.sqrt(largo2))
        zona &= ~((t >= 0.0) & (t <= 1.05) & (dist <= ancho_caps))
        zona &= np.hypot(xx - mano.palma[0], yy - mano.palma[1]) > mano.radio_palma
    pixeles = imagen[zona]
    if pixeles.shape[0] < 30:
        return None
    return _hist_hs(pixeles)


def _similitud(imagen, mascara, hist_torso) -> float | None:
    pixeles = imagen[mascara]
    if pixeles.shape[0] < 30:
        return None
    hist = _hist_hs(pixeles)
    return _bhattacharyya(hist, hist_torso)


def _hist_hs(pixeles_bgr: np.ndarray) -> np.ndarray:
    b = pixeles_bgr[:, 0].astype(float) / 255.0
    g = pixeles_bgr[:, 1].astype(float) / 255.0
    r = pixeles_bgr[:, 2].astype(float) / 255.0
    maximo = np.maximum(np.maximum(r, g), b)
    minimo = np.minimum(np.minimum(r, g), b)
    delta = maximo - minimo
    sat = np.divide(delta, maximo, out=np.zeros_like(delta), where=maximo > 1e-6)
    tono = np.zeros_like(delta)
    mascara_r = (maximo == r) & (delta > 1e-6)
    mascara_g = (maximo == g) & (delta > 1e-6) & (maximo != r)
    mascara_b = (maximo == b) & (delta > 1e-6) & (maximo != r) & (maximo != g)
    # El cociente solo se calcula en píxeles con color. En el gris, delta es 0
    # y dividir el array entero dispara el aviso aunque luego no se use.
    tono[mascara_r] = np.mod((g[mascara_r] - b[mascara_r]) / delta[mascara_r], 6.0)
    tono[mascara_g] = (b[mascara_g] - r[mascara_g]) / delta[mascara_g] + 2.0
    tono[mascara_b] = (r[mascara_b] - g[mascara_b]) / delta[mascara_b] + 4.0
    tono = tono / 6.0
    ht = np.clip((tono * 16).astype(int), 0, 15)
    hs = np.clip((sat * 4).astype(int), 0, 3)
    hist = np.zeros(16 * 4, dtype=float)
    np.add.at(hist, ht * 4 + hs, 1.0)
    total = hist.sum()
    if total <= 0:
        return hist
    return hist / total


def _bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.sqrt(a * b)))
