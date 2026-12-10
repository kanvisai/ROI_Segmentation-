"""Fase 6. Sostener o retirar la alarma sin nombrar el objeto ni el contenedor."""

from __future__ import annotations

import numpy as np

from config import Config
from tipos import FramePose, Pista


def leer_alarma(
    frames: list[FramePose],
    pistas: list[Pista],
    decision: dict,
    cfg: Config,
    forma_frame: tuple[int, int] | None = None,
) -> dict:
    if any(mano["estado"] == "no_fiable" for mano in decision["manos"].values()):
        return {"alarma": "sin_cambio", "motivo": "no_fiable"}
    utiles = [p for p in pistas if p.estado == "confirmada"]
    if not utiles:
        return {"alarma": "retirar", "motivo": "mano_vacia"}

    # Pista más reciente (no la más larga): evita hidden/separated por un track
    # muerto temprano cuando hay otro cerca del torso al final.
    pista = max(
        utiles,
        key=lambda p: (
            p.vistas()[-1].frame if p.vistas() else -1,
            len(p.vistas()),
        ),
    )
    ultima = pista.vistas()[-1]
    frame = next(f for f in frames if f.frame == ultima.frame)
    sale = _sujeto_sale_de_escena(frames)
    en_mano = _objeto_seguia_en_mano(ultima, frame)
    palmas_vacias = _palmas_vacias_al_final(decision)

    if frame.torso is None or frame.altura <= 1.0:
        if decision["sigue_al_final"]:
            return {"alarma": "retirar", "motivo": "sigue_en_mano"}
        if sale and en_mano:
            return {"alarma": "retirar", "motivo": "sale_de_escena"}
        return {"alarma": "sin_cambio", "motivo": "sin_torso"}

    dist = float(np.hypot(ultima.centro[0] - frame.torso[0], ultima.centro[1] - frame.torso[1]))
    cerca_torso = dist <= cfg.torso_cerca_alturas * frame.altura
    reciente = _vista_reciente_respecto_sujeto(frames, ultima.frame, cfg)

    # Clip acaba con el objeto junto al torso (ocultación en curso) → robo,
    # aunque el track siga marcado como en mano. Excepción HOI: el 1.er
    # objeto sigue claramente en la mano (contacto/palma/altura) → no oculto.
    if cerca_torso and reciente and (palmas_vacias or decision["sigue_al_final"]):
        if _sigue_primer_objeto_en_mano(ultima, frame, decision, palmas_vacias, cfg):
            return {"alarma": "retirar", "motivo": "sigue_en_mano"}
        if _parece_falso_oculto(frames, pista, ultima, cfg, forma_frame):
            return {"alarma": "retirar", "motivo": "sale_de_escena"}
        return {"alarma": "sostener", "motivo": "oculto_en_cuerpo"}

    if decision["sigue_al_final"]:
        return {"alarma": "retirar", "motivo": "sigue_en_mano"}
    if dist > cfg.separado_alturas * frame.altura:
        return {"alarma": "retirar", "motivo": "separado_visible"}

    # Sale de escena con el objeto aún en la mano (y no oculto junto al torso).
    if sale and en_mano:
        return {"alarma": "retirar", "motivo": "sale_de_escena"}
    return {"alarma": "sin_cambio", "motivo": "dudoso"}


def _sigue_primer_objeto_en_mano(
    ultima,
    frame: FramePose,
    decision: dict,
    palmas_vacias: bool,
    cfg: Config,
) -> bool:
    """True si el track sigue siendo el objeto en mano (roles HOI: hand/1st object).

    Distingue hold visible (sigue en mano) de ocultación bajo torso/bolsillo:
    contacto alto, cerca de la palma y por encima del torso.
    """
    if not decision["sigue_al_final"] or palmas_vacias:
        return False
    contacto = float(ultima.contacto or 0.0)
    if contacto < float(cfg.hoi_sigue_contacto_min):
        return False
    mano = frame.manos.get(ultima.lado) if frame is not None else None
    if mano is None or not mano.visible or ultima.centro is None:
        return False
    radio = max(float(mano.radio_palma), 1.0)
    dist_palma = float(
        np.hypot(ultima.centro[0] - mano.palma[0], ultima.centro[1] - mano.palma[1])
    ) / radio
    if dist_palma > float(cfg.hoi_sigue_palma_max):
        return False
    if frame.torso is None or frame.altura <= 1.0:
        return False
    dy = (float(ultima.centro[1]) - float(frame.torso[1])) / float(frame.altura)
    return dy <= float(cfg.hoi_sigue_dy_max)


def _parece_falso_oculto(
    frames: list[FramePose],
    pista: Pista,
    ultima,
    cfg: Config,
    forma_frame: tuple[int, int] | None,
) -> bool:
    """Duración / borde: FP largos o con objeto junto al límite del frame."""
    nframes = len(frames)
    nvis = len(pista.vistas())
    if nframes > int(cfg.oculto_nframes_max):
        return True
    if nvis > int(cfg.oculto_nvis_max):
        return True
    alto, ancho = _resolver_forma(frames, forma_frame)
    if alto is None or ancho is None or ultima.centro is None:
        return False
    x, y = float(ultima.centro[0]), float(ultima.centro[1])
    borde = min(x, y, ancho - 1 - x, alto - 1 - y)
    return borde < float(cfg.oculto_edge_min)


def _resolver_forma(
    frames: list[FramePose],
    forma_frame: tuple[int, int] | None,
) -> tuple[int | None, int | None]:
    if forma_frame is not None:
        return int(forma_frame[0]), int(forma_frame[1])
    return None, None


def _vista_reciente_respecto_sujeto(frames: list[FramePose], frame_vista: int, cfg: Config) -> bool:
    """True si la última vista real no queda lejos del último fotograma con sujeto."""
    ultimo_sujeto = _ultimo_frame_con_sujeto(frames)
    if ultimo_sujeto is None:
        return False
    return int(ultimo_sujeto) - int(frame_vista) <= int(cfg.oculto_max_hueco)


def _ultimo_frame_con_sujeto(frames: list[FramePose]) -> int | None:
    for frame in reversed(frames):
        if frame.sujeto:
            return int(frame.frame)
    return None


def _palmas_vacias_al_final(decision: dict) -> bool:
    """Último fotograma sin mano 'sujeta' (antes exigía los 3 finales)."""
    if not decision["por_frame"]:
        return False
    ultimo = decision["por_frame"][-1]
    for mano in ultimo["manos"].values():
        if mano["estado"] == "sujeta":
            return False
    return True


def _sujeto_presente_al_final(frames: list[FramePose], cola: int = 3) -> bool:
    if not frames:
        return False
    return any(frame.sujeto for frame in frames[-cola:])


def _sujeto_sale_de_escena(frames: list[FramePose], cola: int = 3) -> bool:
    """True si el sujeto estuvo y al final ya no aparece en la cola."""
    if len(frames) < cola + 1:
        return False
    hubo = any(frame.sujeto for frame in frames)
    return bool(hubo) and not _sujeto_presente_al_final(frames, cola)


def _objeto_seguia_en_mano(ultima, frame: FramePose) -> bool:
    """Última vista del track aún pegada a una palma (sale con el objeto)."""
    if ultima.predicho:
        return False
    if float(ultima.contacto or 0.0) > 0.0:
        return True
    mano = frame.manos.get(ultima.lado) if frame is not None else None
    if mano is None or not mano.visible:
        return False
    dist = float(np.hypot(ultima.centro[0] - mano.palma[0], ultima.centro[1] - mano.palma[1]))
    return dist <= 2.5 * max(float(mano.radio_palma), 1.0)
