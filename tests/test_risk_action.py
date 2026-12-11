"""Campo risk_action en JSON / summary, sin GPU ni nombres de clip."""

from __future__ import annotations

import json

import numpy as np

from config import Config
from main import resumir
from pipeline import a_json, procesar
from risk_action import (
    HAND_AMBAS,
    HAND_DER,
    HAND_IZQ,
    TYPE_BOLS_DER,
    TYPE_BOLS_IZQ,
    TYPE_BOLSO,
    TYPE_CINTURA,
    TYPE_ESPALDA,
    evaluar_risk_action,
)
from tipos import FramePose, ManoObs, PersonaCruda


def _mano(frame: int, palma: np.ndarray, lado: str = "izquierda") -> ManoObs:
    # risk_action mira la muñeca; la dejamos ~12 px detrás de la “palma” de prueba.
    return ManoObs(
        lado=lado,
        frame=frame,
        t=frame / 12.0,
        muneca=np.asarray(palma, dtype=float),
        codo=np.asarray(palma, dtype=float) - np.array([40.0, 0.0]),
        palma=np.asarray(palma, dtype=float),
        radio=50.0,
        radio_palma=20.0,
        direccion=np.array([1.0, 0.0]),
        puntos_agarre=[tuple(float(x) for x in palma)],
        confianza=0.9,
        visible=True,
        interpolada=False,
        abierta=False,
    )


def _frame(
    i: int,
    manos: dict,
    *,
    torso=(120.0, 200.0),
    altura=400.0,
    caderas=None,
) -> FramePose:
    return FramePose(
        frame=i,
        t=i / 12.0,
        sujeto=True,
        caja=(20, 20, 220, 420),
        torso=torso,
        altura=altura,
        caderas=caderas or {},
        manos=manos,
    )


def test_risk_action_false_manos_lejos():
    # Muñecas delante, lejos del torso/cadera.
    frames = [
        _frame(
            i,
            {
                "izquierda": _mano(i, np.array([40.0, 180.0]), "izquierda"),
                "derecha": _mano(i, np.array([200.0, 180.0]), "derecha"),
            },
            caderas={
                "izquierda": np.array([100.0, 280.0]),
                "derecha": np.array([140.0, 280.0]),
            },
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=3)
    assert risk == {"hand_risk_action": "false"}


def test_risk_action_bolsillo_izquierdo():
    cadera = np.array([95.0, 290.0])
    frames = [
        _frame(
            i,
            {"izquierda": _mano(i, cadera + np.array([2.0, 8.0]), "izquierda")},
            caderas={"izquierda": cadera, "derecha": np.array([145.0, 290.0])},
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=4)
    assert risk["hand_risk_action"] == "true"
    assert risk["hand"] == HAND_IZQ
    assert risk["type"] == TYPE_BOLS_IZQ


def test_risk_action_bolsillo_mano_separada_no_cuenta():
    """Cerca de la cadera pero con |dx|/h ~0.10 → fuera del bolsillo más pegado."""
    cadera = np.array([95.0, 290.0])
    # altura=400 → |dx|=40 px = 0.10h (antes entraba; ahora umbral 0.08h).
    frames = [
        _frame(
            i,
            {"izquierda": _mano(i, cadera + np.array([-40.0, 8.0]), "izquierda")},
            caderas={"izquierda": cadera, "derecha": np.array([145.0, 290.0])},
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, Config(risk_action_n_frames=4))
    assert risk == {"hand_risk_action": "false"}


def test_risk_action_bolsillo_derecho():
    cadera = np.array([150.0, 290.0])
    frames = [
        _frame(
            i,
            {"derecha": _mano(i, cadera + np.array([-2.0, 6.0]), "derecha")},
            caderas={"izquierda": np.array([90.0, 290.0]), "derecha": cadera},
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=4)
    assert risk["hand_risk_action"] == "true"
    assert risk["hand"] == HAND_DER
    assert risk["type"] == TYPE_BOLS_DER


def test_risk_action_cintura():
    torso = (120.0, 200.0)
    # Entre torso y cadera, en el eje, lejos del bolsillo.
    frames = [
        _frame(
            i,
            {"izquierda": _mano(i, np.array([120.0, 235.0]), "izquierda")},
            torso=torso,
            caderas={
                "izquierda": np.array([100.0, 300.0]),
                "derecha": np.array([140.0, 300.0]),
            },
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=4)
    assert risk["hand_risk_action"] == "true"
    assert risk["hand"] == HAND_IZQ
    assert risk["type"] == TYPE_CINTURA


def test_risk_action_espalda_ambas_manos():
    torso = (120.0, 200.0)
    frames = [
        _frame(
            i,
            {
                "izquierda": _mano(i, np.array([112.0, 245.0]), "izquierda"),
                "derecha": _mano(i, np.array([128.0, 248.0]), "derecha"),
            },
            torso=torso,
            caderas={
                "izquierda": np.array([100.0, 285.0]),
                "derecha": np.array([140.0, 285.0]),
            },
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=4)
    assert risk["hand_risk_action"] == "true"
    assert risk["hand"] == HAND_AMBAS
    assert risk["type"] == TYPE_ESPALDA


def test_risk_action_bolso_lateral():
    cadera = np.array([150.0, 290.0])
    # Fuera a la derecha del cuerpo.
    frames = [
        _frame(
            i,
            {"derecha": _mano(i, np.array([210.0, 300.0]), "derecha")},
            caderas={"izquierda": np.array([90.0, 290.0]), "derecha": cadera},
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=4)
    assert risk["hand_risk_action"] == "true"
    assert risk["hand"] == HAND_DER
    assert risk["type"] == TYPE_BOLSO


def test_risk_action_en_resultado_y_summary():
    personas = [[_persona()]] * 3
    resultado = procesar(personas, [0.0, 0.1, 0.2], [[] for _ in personas], Config())
    assert "risk_action" in resultado
    assert resultado["risk_action"]["hand_risk_action"] in {"true", "false"}

    resumen = resumir(resultado, "clip_x")
    assert resumen["risk_action"] == resultado["risk_action"]

    publicado = json.loads(a_json(resultado))
    assert "risk_action" in publicado
    assert publicado["risk_action"]["hand_risk_action"] in {"true", "false"}


def test_risk_action_true_en_json_publicado():
    cadera = np.array([95.0, 290.0])
    frames = [
        _frame(
            i,
            {"izquierda": _mano(i, cadera + np.array([2.0, 8.0]), "izquierda")},
            caderas={"izquierda": cadera, "derecha": np.array([145.0, 290.0])},
        )
        for i in range(5)
    ]
    risk = evaluar_risk_action(frames, n_min=4)
    payload = {"risk_action": risk, "alarma": "sin_cambio", "motivo_alarma": "dudoso"}
    publicado = json.loads(a_json(payload))
    assert publicado["risk_action"] == {
        "hand_risk_action": "true",
        "hand": "mano izquierda",
        "type": "bolsillo_izquiedo",
    }


def test_risk_action_misma_zona_pero_se_mueve_es_false():
    """Misma zona (bolsillo) N frames, pero la muñeca deriva → false."""
    cadera = np.array([95.0, 290.0])
    # Desplazamientos crecientes dentro del bolsillo pegado (|dx|≤0.08h=32px).
    offsets = [
        np.array([2.0, 8.0]),
        np.array([8.0, 14.0]),
        np.array([14.0, 20.0]),
        np.array([20.0, 26.0]),
        np.array([26.0, 30.0]),
    ]
    frames = [
        _frame(
            i,
            {"izquierda": _mano(i, cadera + offsets[i], "izquierda")},
            caderas={"izquierda": cadera, "derecha": np.array([145.0, 290.0])},
        )
        for i in range(5)
    ]
    cfg = Config(risk_action_n_frames=4, risk_action_max_drift=0.06)
    risk = evaluar_risk_action(frames, cfg)
    assert risk == {"hand_risk_action": "false"}


def test_risk_action_n_frames_desde_config():
    cadera = np.array([95.0, 290.0])
    frames = [
        _frame(
            i,
            {"izquierda": _mano(i, cadera + np.array([2.0, 8.0]), "izquierda")},
            caderas={"izquierda": cadera, "derecha": np.array([145.0, 290.0])},
        )
        for i in range(3)
    ]
    # Solo 3 frames quietos; con N=4 (default) debe ser false.
    risk = evaluar_risk_action(frames, Config(risk_action_n_frames=4))
    assert risk == {"hand_risk_action": "false"}
    risk_ok = evaluar_risk_action(frames, Config(risk_action_n_frames=3))
    assert risk_ok["hand_risk_action"] == "true"
    assert Config().risk_action_n_frames == 4


def _persona() -> PersonaCruda:
    kp = np.zeros((17, 3), dtype=float)
    kp[:, 2] = 0.95
    kp[0] = (120, 80, 0.95)
    kp[5] = (100, 140, 0.95)
    kp[6] = (140, 140, 0.95)
    kp[7] = (85, 190, 0.95)
    kp[8] = (155, 190, 0.95)
    kp[9] = (70, 230, 0.95)
    kp[10] = (170, 230, 0.95)
    kp[11] = (105, 280, 0.95)
    kp[12] = (135, 280, 0.95)
    return PersonaCruda(caja=(40, 40, 200, 400), keypoints=kp, confianza=0.9)
