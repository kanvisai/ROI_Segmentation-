"""Riesgo de ocultación por pose: bolsillo, cintura, espalda o bolso.

`hand_risk_action` solo es true si durante N frames la mano permanece en la
misma zona y la posición relativa cuerpo/mano no se mueve (deriva acotada).
No usa nombres de clip.
"""

from __future__ import annotations

from config import Config
from tipos import FramePose

HAND_IZQ = "mano izquierda"
HAND_DER = "mano derecha"
HAND_AMBAS = "ambas manos"

TYPE_ESPALDA = "espalda"
TYPE_CINTURA = "cintura"
TYPE_BOLS_IZQ = "bolsillo_izquiedo"
TYPE_BOLS_DER = "bolsillo_derecho"
TYPE_BOLSO = "bolso"

_FALSE = {"hand_risk_action": "false"}


def evaluar_risk_action(
    frames: list[FramePose],
    cfg: Config | None = None,
    n_min: int | None = None,
) -> dict:
    """Devuelve `risk_action` para el clip (true/false + hand/type si aplica)."""
    cfg = cfg or Config()
    n_req = max(1, int(n_min if n_min is not None else cfg.risk_action_n_frames))
    if not frames:
        return dict(_FALSE)

    muestras: list[tuple[tuple[str, str], tuple[float, ...]] | None] = []
    for frame in frames:
        etiqueta = _etiqueta_frame(frame, cfg)
        if etiqueta is None:
            muestras.append(None)
            continue
        rel = _pos_relativa(frame, etiqueta[0], etiqueta[1], cfg)
        if rel is None:
            muestras.append(None)
            continue
        muestras.append((etiqueta, rel))

    mejor = _racha_estable(muestras, n_req, float(cfg.risk_action_max_drift))
    if mejor is None:
        return dict(_FALSE)
    hand, tipo = mejor
    return {
        "hand_risk_action": "true",
        "hand": hand,
        "type": tipo,
    }


def _etiqueta_frame(frame: FramePose, cfg: Config) -> tuple[str, str] | None:
    if frame.torso is None or frame.altura <= 1.0:
        return None
    if _espalda_cand(frame, "izquierda", cfg) and _espalda_cand(frame, "derecha", cfg):
        return HAND_AMBAS, TYPE_ESPALDA

    zona_izq = _zona_mano(frame, "izquierda", cfg)
    zona_der = _zona_mano(frame, "derecha", cfg)

    if zona_izq == "cintura" and zona_der == "cintura":
        return HAND_AMBAS, TYPE_CINTURA
    if zona_izq == "bolso" and zona_der == "bolso":
        return HAND_AMBAS, TYPE_BOLSO

    for zona, hand in ((zona_izq, HAND_IZQ), (zona_der, HAND_DER)):
        if zona == TYPE_BOLS_IZQ:
            return hand, TYPE_BOLS_IZQ
        if zona == TYPE_BOLS_DER:
            return hand, TYPE_BOLS_DER
    for zona, hand in ((zona_izq, HAND_IZQ), (zona_der, HAND_DER)):
        if zona == "cintura":
            return hand, TYPE_CINTURA
    for zona, hand in ((zona_izq, HAND_IZQ), (zona_der, HAND_DER)):
        if zona == "bolso":
            return hand, TYPE_BOLSO
    return None


def _pos_relativa(
    frame: FramePose,
    hand: str,
    tipo: str,
    cfg: Config,
) -> tuple[float, ...] | None:
    """Posición normalizada muñeca(s) respecto a torso/cadera (unidad = altura)."""
    if frame.torso is None or frame.altura <= 1.0:
        return None
    altura = float(frame.altura)
    tx, ty = float(frame.torso[0]), float(frame.torso[1])

    def un_lado(lado: str) -> tuple[float, float, float, float] | None:
        geo = _geo_mano(frame, lado, cfg)
        if geo is None:
            return None
        mx, my, _tx, _ty, hx, hy, _h, _dt, _dc = geo
        return (
            (mx - tx) / altura,
            (my - ty) / altura,
            (mx - hx) / altura,
            (my - hy) / altura,
        )

    if hand == HAND_AMBAS:
        izq = un_lado("izquierda")
        der = un_lado("derecha")
        if izq is None or der is None:
            return None
        return izq + der
    lado = "izquierda" if hand == HAND_IZQ else "derecha"
    uno = un_lado(lado)
    return uno


def _racha_estable(
    muestras: list[tuple[tuple[str, str], tuple[float, ...]] | None],
    n_min: int,
    max_drift: float,
) -> tuple[str, str] | None:
    """Ventana de n_min frames: misma zona y diámetro relativo ≤ max_drift.

    Si la mano se mueve dentro de la ventana (cualquier par de frames con
    deriva > max_drift), esa ventana no cuenta.
    """
    n = len(muestras)
    if n_min <= 0 or n < n_min:
        return None
    for i in range(0, n - n_min + 1):
        ventana = muestras[i : i + n_min]
        if any(m is None for m in ventana):
            continue
        etiqueta0 = ventana[0][0]
        if any(m[0] != etiqueta0 for m in ventana):
            continue
        rels = [m[1] for m in ventana]
        diametro = 0.0
        roto = False
        for a in range(len(rels)):
            for b in range(a + 1, len(rels)):
                diametro = max(diametro, _deriva(rels[a], rels[b]))
                if diametro > max_drift:
                    roto = True
                    break
            if roto:
                break
        if not roto:
            return etiqueta0
    return None


def _deriva(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) != len(b):
        return 1e9
    return float(sum((x - y) * (x - y) for x, y in zip(a, b)) ** 0.5)


def _espalda_cand(frame: FramePose, lado: str, cfg: Config) -> bool:
    geo = _geo_mano(frame, lado, cfg)
    if geo is None:
        return False
    mx, my, tx, ty, _hx, hy, altura, dist_torso, _dist_cadera = geo
    return (
        abs(mx - tx) <= 0.14 * altura
        and ty + 0.05 * altura <= my <= hy + 0.08 * altura
        and dist_torso <= 0.22 * altura
    )


def _geo_mano(frame: FramePose, lado: str, cfg: Config):
    mano = frame.manos.get(lado)
    if mano is None or not mano.visible or mano.muneca is None or frame.torso is None:
        return None
    altura = float(frame.altura)
    if altura <= 1.0:
        return None
    mx, my = float(mano.muneca[0]), float(mano.muneca[1])
    tx, ty = float(frame.torso[0]), float(frame.torso[1])
    hx, hy = _cadera(frame, lado, tx, ty, altura, cfg)
    return (
        mx,
        my,
        tx,
        ty,
        hx,
        hy,
        altura,
        _hypot(mx - tx, my - ty),
        _hypot(mx - hx, my - hy),
    )


def _zona_mano(frame: FramePose, lado: str, cfg: Config) -> str | None:
    geo = _geo_mano(frame, lado, cfg)
    if geo is None:
        return None
    mx, my, tx, ty, hx, hy, altura, dist_torso, dist_cadera = geo

    # Más pegada al cuerpo que 0.14h / |dx| 0.10h: evita manos solo “cerca”.
    if (
        dist_cadera <= 0.10 * altura
        and abs(mx - hx) <= 0.08 * altura
        and abs(my - hy) <= 0.12 * altura
        and my >= hy - 0.05 * altura
    ):
        return TYPE_BOLS_IZQ if lado == "izquierda" else TYPE_BOLS_DER

    if (
        abs(mx - tx) <= 0.16 * altura
        and ty + 0.05 * altura <= my <= hy - 0.02 * altura
        and dist_torso <= 0.22 * altura
        and dist_cadera > 0.10 * altura
    ):
        return "cintura"

    if lado == "izquierda":
        fuera = mx <= hx - 0.12 * altura
    else:
        fuera = mx >= hx + 0.12 * altura
    if fuera and my >= hy - 0.08 * altura and dist_cadera <= 0.50 * altura:
        return "bolso"
    return None


def _cadera(
    frame: FramePose,
    lado: str,
    tx: float,
    ty: float,
    altura: float,
    cfg: Config,
) -> tuple[float, float]:
    cadera = frame.caderas.get(lado) if frame.caderas else None
    if cadera is not None:
        return float(cadera[0]), float(cadera[1])
    offset = 0.12 * altura
    dx = -offset if lado == "izquierda" else offset
    return tx + dx, ty + float(cfg.cadera_fraccion_altura) * altura


def _hypot(dx: float, dy: float) -> float:
    return float((dx * dx + dy * dy) ** 0.5)
