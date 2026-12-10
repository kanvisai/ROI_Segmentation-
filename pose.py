"""Fase 1. Persona y manos a partir de keypoints de YOLO-pose.

La palma se estima igual que en el detector existente: el antebrazo se
prolonga más allá de la muñeca y un abanico de puntos marca la pinza.
Izquierda y derecha son las de la persona (COCO 9 y 10).
"""

from __future__ import annotations

import numpy as np

from config import Config
from tipos import FramePose, ManoObs, PersonaCruda

MUNECA_IZQ, MUNECA_DER = 9, 10
CODO_IZQ, CODO_DER = 7, 8
HOMBRO_IZQ, HOMBRO_DER = 5, 6
CADERA_IZQ, CADERA_DER = 11, 12
NARIZ = 0

LADOS = (
    ("izquierda", MUNECA_IZQ, CODO_IZQ, CADERA_IZQ),
    ("derecha", MUNECA_DER, CODO_DER, CADERA_DER),
)


def tiene_cabeza(persona: PersonaCruda, umbral: float) -> bool:
    kp = persona.keypoints
    if kp is None or len(kp) < 7:
        return False
    nariz = float(kp[NARIZ][2])
    hombro = max(float(kp[HOMBRO_IZQ][2]), float(kp[HOMBRO_DER][2]))
    return nariz >= umbral or hombro >= umbral


def preparar(
    personas: list[list[PersonaCruda]],
    tiempos: list[float],
    cfg: Config,
) -> list[FramePose]:
    sujetos = anclar(personas, cfg)
    crudas = [_extraer(persona, i, tiempos[i], cfg) for i, persona in enumerate(sujetos)]
    _suavizar_munecas(crudas, tiempos, cfg)
    _marcar_cruces(crudas, cfg)
    return [_cerrar(item, sujetos[item["frame"]], cfg) for item in crudas]


def anclar(personas: list[list[PersonaCruda]], cfg: Config) -> list[PersonaCruda | None]:
    """Una persona por clip. Si se pierde, no se salta a un transeúnte."""
    elegido: PersonaCruda | None = None
    perdidos = 0
    salida: list[PersonaCruda | None] = []
    for frame in personas:
        validas = [p for p in frame if tiene_cabeza(p, cfg.conf_cabeza)]
        if elegido is None:
            if not validas:
                salida.append(None)
                continue
            elegido = max(validas, key=lambda p: (_altura(p), p.confianza))
            perdidos = 0
            salida.append(elegido)
            continue
        compatibles = []
        for persona in validas:
            iou = _iou(elegido.caja, persona.caja)
            munecas = _distancia_munecas(elegido, persona, cfg.conf_mano)
            if iou >= cfg.ancla_iou_min or (
                munecas is not None and munecas <= cfg.ancla_muneca_max_px
            ):
                compatibles.append((iou, -(munecas if munecas is not None else 1e9), persona))
        if not compatibles:
            perdidos += 1
            salida.append(None)
            if perdidos > cfg.ancla_perdidos_max:
                elegido = None
            continue
        elegido = max(compatibles)[2]
        perdidos = 0
        salida.append(elegido)
    return salida


def manos_de_keypoints(
    kp: np.ndarray,
    altura: float,
    frame: int,
    t: float,
    cfg: Config,
    interpolada: dict[str, bool] | None = None,
    cruce: bool = False,
    conf_cruda: np.ndarray | None = None,
) -> dict[str, ManoObs]:
    """`conf_cruda` es la confianza de YOLO antes de suavizar o interpolar."""
    radio = max(20.0, cfg.radio_mano_rel * max(altura, 1.0))
    interpolada = interpolada or {}
    cruda = np.asarray(kp, dtype=float)[:, 2] if conf_cruda is None else np.asarray(conf_cruda, dtype=float)
    manos: dict[str, ManoObs] = {}
    for lado, muneca, codo, cadera in LADOS:
        if muneca >= len(kp) or float(kp[muneca][2]) < cfg.conf_mano:
            continue
        if not brazo_fiable(cruda, muneca, codo, cfg):
            continue
        muneca_xy = np.array([float(kp[muneca][0]), float(kp[muneca][1])], dtype=float)
        codo_xy = None
        dx, dy = 0.0, 1.0
        if codo < len(kp) and float(kp[codo][2]) >= cfg.conf_mano:
            codo_xy = np.array([float(kp[codo][0]), float(kp[codo][1])], dtype=float)
            vector = muneca_xy - codo_xy
            norma = float(np.hypot(vector[0], vector[1]))
            if norma > 1.0:
                dx, dy = float(vector[0] / norma), float(vector[1] / norma)
        direccion = np.array([dx, dy], dtype=float)
        palma = muneca_xy + 0.28 * radio * direccion
        radio_palma = max(10.0, radio * 0.38)
        perpendicular = np.array([-dy, dx], dtype=float)
        puntos = [tuple(palma.tolist())]
        # El abanico queda en la pinza, no un antebrazo más allá: si no, el
        # punto cae en la balda o en la luz y SAM segmenta el fondo.
        for k in (-0.55, -0.28, 0.0, 0.28, 0.55):
            punto = palma + 0.35 * radio_palma * direccion + k * radio_palma * perpendicular
            puntos.append((float(punto[0]), float(punto[1])))
        manos[lado] = ManoObs(
            lado=lado,
            frame=frame,
            t=t,
            muneca=muneca_xy,
            codo=codo_xy,
            palma=palma,
            radio=radio,
            radio_palma=radio_palma,
            direccion=direccion,
            puntos_agarre=puntos,
            confianza=float(kp[muneca][2]),
            visible=True,
            interpolada=bool(interpolada.get(lado, False)),
            abierta=_brazo_colgando(kp, muneca, codo, cadera, altura, cfg.conf_mano),
            cruce_pose=cruce,
        )
    return manos


def brazo_fiable(conf: np.ndarray, muneca: int, codo: int, cfg: Config) -> bool:
    """Muñeca y codo por encima de su umbral. Sin los dos, la palma es una conjetura."""
    if muneca >= len(conf) or float(conf[muneca]) < cfg.conf_muneca_min:
        return False
    if cfg.conf_codo_min > 0.0 and (codo >= len(conf) or float(conf[codo]) < cfg.conf_codo_min):
        return False
    return True


def _suavizar_munecas(crudas: list[dict], tiempos: list[float], cfg: Config) -> None:
    for lado, indice, _, _ in LADOS:
        serie = []
        observada = []
        confianza = []
        for item in crudas:
            punto = item["munecas"].get(lado)
            serie.append(None if punto is None else (punto[0], punto[1]))
            observada.append(punto is not None)
            confianza.append(0.0 if punto is None else float(punto[2]))
        sx, ix = _rts([None if p is None else p[0] for p in serie], observada, confianza, tiempos)
        sy, iy = _rts([None if p is None else p[1] for p in serie], observada, confianza, tiempos)
        for i, item in enumerate(crudas):
            if not observada[i] and not (ix[i] or iy[i]):
                continue
            if observada[i] or ix[i]:
                base = item["munecas"].get(lado)
                conf = float(base[2]) if base is not None else 0.3
                item["munecas"][lado] = (float(sx[i]), float(sy[i]), conf)
                item["interpolada"][lado] = (not observada[i]) and ix[i]


def _marcar_cruces(crudas: list[dict], cfg: Config) -> None:
    if not cfg.permitir_cruce_pose:
        return
    previo = None
    for item in crudas:
        actual = item["munecas"]
        if previo is not None and "izquierda" in previo and "derecha" in previo:
            if "izquierda" in actual and "derecha" in actual:
                normal = _suma(previo["izquierda"], actual["izquierda"]) + _suma(
                    previo["derecha"], actual["derecha"]
                )
                cruzado = _suma(previo["izquierda"], actual["derecha"]) + _suma(
                    previo["derecha"], actual["izquierda"]
                )
                if cruzado + 30.0 < normal and cruzado < 0.5 * max(normal, 1.0):
                    actual["izquierda"], actual["derecha"] = (
                        actual["derecha"],
                        actual["izquierda"],
                    )
                    item["cruce"] = True
        if "izquierda" in actual and "derecha" in actual:
            previo = actual


def _cerrar(item: dict, persona: PersonaCruda | None, cfg: Config) -> FramePose:
    if persona is None:
        return FramePose(
            frame=item["frame"],
            t=item["t"],
            sujeto=False,
            caja=None,
            torso=None,
            altura=0.0,
            caderas={},
            manos={},
            keypoints=None,
        )
    kp = np.array(persona.keypoints, dtype=float, copy=True)
    conf_cruda = kp[:, 2].copy()
    for lado, indice, _, _ in LADOS:
        punto = item["munecas"].get(lado)
        if punto is not None and indice < len(kp):
            kp[indice][0] = punto[0]
            kp[indice][1] = punto[1]
            if item["interpolada"].get(lado):
                kp[indice][2] = max(float(kp[indice][2]), cfg.conf_mano)
    altura = _altura(persona)
    manos = manos_de_keypoints(
        kp, altura, item["frame"], item["t"], cfg, item["interpolada"], item["cruce"], conf_cruda
    )
    return FramePose(
        frame=item["frame"],
        t=item["t"],
        sujeto=True,
        caja=tuple(int(v) for v in persona.caja),
        torso=_torso(kp, persona.caja),
        altura=altura,
        caderas=_caderas(kp, cfg.conf_mano),
        manos=manos,
        keypoints=kp,
    )


def _extraer(persona: PersonaCruda | None, frame: int, t: float, cfg: Config) -> dict:
    munecas = {}
    umbral = max(cfg.conf_mano, cfg.conf_muneca_min)
    if persona is not None:
        kp = persona.keypoints
        for lado, indice, _, _ in LADOS:
            if indice < len(kp) and float(kp[indice][2]) >= umbral:
                munecas[lado] = (float(kp[indice][0]), float(kp[indice][1]), float(kp[indice][2]))
    return {
        "frame": frame,
        "t": float(t),
        "munecas": munecas,
        "interpolada": {},
        "cruce": False,
    }


def _cov_proceso(dt: float, sigma: float) -> np.ndarray:
    """Ruido de proceso en píxeles. `sigma` es el salto de posición admisible en este paso."""
    salto = max(sigma, 1.0)
    return np.array([[salto**2, 0.0], [0.0, (salto / dt) ** 2]], dtype=float)


def _rts(valores, observada, confianza, tiempos):
    """Suavizado RTS de una coordenada. Los huecos de hasta dos muestras se marcan.

    Un alcance a la estantería mueve la muñeca más de cien píxeles en un fotograma.
    Si el salto medido es grande y la confianza es alta, se abre el ruido de proceso
    para seguir la medida en lugar de dejar la mano pegada al torso.
    """
    n = len(valores)
    xs = np.zeros(n)
    vs = np.zeros(n)
    ps = np.zeros((n, 2, 2))
    procesos = [np.zeros((2, 2)) for _ in range(n)]
    visto = np.zeros(n, dtype=bool)
    x = 0.0
    v = 0.0
    p = np.diag([400.0, 400.0])
    iniciado = False
    for i in range(n):
        dt = 1.0 / 12.0
        if iniciado and i > 0:
            dt = max(1e-3, float(tiempos[i] - tiempos[i - 1]))
            f = np.array([[1.0, dt], [0.0, 1.0]])
            pred = f @ np.array([x, v])
            sigma = 28.0
            if observada[i] and valores[i] is not None and float(confianza[i]) >= 0.5:
                salto = abs(float(valores[i]) - float(pred[0]))
                if salto > 45.0:
                    sigma = max(sigma, 0.85 * salto)
            proceso = _cov_proceso(dt, sigma)
            procesos[i] = proceso
            x, v = float(pred[0]), float(pred[1])
            p = f @ p @ f.T + proceso
        if observada[i] and valores[i] is not None:
            ruido = 16.0 / max(float(confianza[i]), 0.2)
            innov = float(valores[i]) - x
            s = float(p[0, 0] + ruido)
            k = p[:, 0] / s
            x = x + float(k[0]) * innov
            v = v + float(k[1]) * innov
            p = p - np.outer(k, p[0])
            iniciado = True
            visto[i] = True
        xs[i] = x
        vs[i] = v
        ps[i] = p
    if not visto.any():
        return xs, np.zeros(n, dtype=bool)
    ultimo = int(np.where(visto)[0][-1])
    sx = xs.copy()
    sv = vs.copy()
    for i in range(ultimo - 1, -1, -1):
        dt = max(1e-3, float(tiempos[i + 1] - tiempos[i]))
        f = np.array([[1.0, dt], [0.0, 1.0]])
        pred = f @ np.array([xs[i], vs[i]])
        p_pred = f @ ps[i] @ f.T + procesos[i + 1]
        try:
            c = ps[i] @ f.T @ np.linalg.inv(p_pred)
        except np.linalg.LinAlgError:
            continue
        corr = np.array([sx[i + 1], sv[i + 1]]) - pred
        estado = np.array([xs[i], vs[i]]) + c @ corr
        sx[i], sv[i] = float(estado[0]), float(estado[1])
    interpolada = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if observada[i]:
            i += 1
            continue
        j = i
        while j < n and not observada[j]:
            j += 1
        if i > 0 and j < n and observada[i - 1] and (j - i) <= 2:
            interpolada[i:j] = True
        i = j
    return sx, interpolada


def _brazo_colgando(kp, muneca, codo, cadera, altura, umbral) -> bool:
    if max(muneca, codo, cadera) >= len(kp):
        return False
    if float(kp[muneca][2]) < umbral or float(kp[codo][2]) < umbral:
        return False
    wx, wy = float(kp[muneca][0]), float(kp[muneca][1])
    ex, ey = float(kp[codo][0]), float(kp[codo][1])
    vx, vy = wx - ex, wy - ey
    norma = float(np.hypot(vx, vy))
    if norma < 16.0 or (vy / norma) < 0.85:
        return False
    ph = max(float(altura), 40.0)
    hx, hy = wx, wy
    if float(kp[cadera][2]) >= umbral:
        hx, hy = float(kp[cadera][0]), float(kp[cadera][1])
    if float(np.hypot(wx - hx, wy - hy)) < 0.28 * ph:
        return False
    if wy < hy + 0.10 * ph:
        return False
    return True


def _altura(persona: PersonaCruda) -> float:
    return float(persona.caja[3] - persona.caja[1])


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union else 0.0


def _distancia_munecas(a: PersonaCruda, b: PersonaCruda, umbral: float) -> float | None:
    total = 0.0
    pares = 0
    for indice in (MUNECA_IZQ, MUNECA_DER):
        if indice >= len(a.keypoints) or indice >= len(b.keypoints):
            continue
        if float(a.keypoints[indice][2]) < umbral or float(b.keypoints[indice][2]) < umbral:
            continue
        total += float(
            np.hypot(
                float(a.keypoints[indice][0] - b.keypoints[indice][0]),
                float(a.keypoints[indice][1] - b.keypoints[indice][1]),
            )
        )
        pares += 1
    if pares == 0:
        return None
    return total / pares


def _suma(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _torso(kp: np.ndarray, caja) -> tuple[float, float]:
    puntos = []
    for indice in (HOMBRO_IZQ, HOMBRO_DER, CADERA_IZQ, CADERA_DER):
        if indice < len(kp) and float(kp[indice][2]) >= 0.15:
            puntos.append((float(kp[indice][0]), float(kp[indice][1])))
    if puntos:
        return (
            sum(p[0] for p in puntos) / len(puntos),
            sum(p[1] for p in puntos) / len(puntos),
        )
    x1, y1, x2, y2 = caja
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _caderas(kp: np.ndarray, umbral: float) -> dict[str, np.ndarray]:
    salida = {}
    for lado, indice in (("izquierda", CADERA_IZQ), ("derecha", CADERA_DER)):
        if indice < len(kp) and float(kp[indice][2]) >= umbral:
            salida[lado] = np.array([float(kp[indice][0]), float(kp[indice][1])], dtype=float)
    return salida
