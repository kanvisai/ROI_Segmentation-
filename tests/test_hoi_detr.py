"""Puerta HOI-DETR para --with_risk_action (sin checkpoint Co-DETR)."""

from __future__ import annotations

from hoi_detr import (
    CLASS_FIRST,
    CLASS_HAND,
    cumple_condiciones_hoi,
    transicion_ocultacion_desde_json,
)


def test_condiciones_pipeline_ok():
    assert cumple_condiciones_hoi(
        {
            "hubo_objeto": True,
            "sigue_al_final": False,
            "motivo_alarma": "dudoso",
        }
    )


def test_condiciones_bloqueadas():
    assert not cumple_condiciones_hoi(
        {"hubo_objeto": True, "sigue_al_final": False, "motivo_alarma": "sale_de_escena"}
    )
    assert not cumple_condiciones_hoi(
        {"hubo_objeto": True, "sigue_al_final": False, "alarm_reason": "exits_frame"}
    )
    assert not cumple_condiciones_hoi(
        {"hubo_objeto": True, "sigue_al_final": False, "motivo_alarma": "en_contenedor"}
    )
    assert not cumple_condiciones_hoi(
        {"hubo_objeto": False, "sigue_al_final": False, "motivo_alarma": "dudoso"}
    )
    assert not cumple_condiciones_hoi(
        {"hubo_objeto": True, "sigue_al_final": True, "motivo_alarma": "dudoso"}
    )


def test_json_hoi_detr_transicion():
    pred = {
        "type": "video",
        "frames": [
            {
                "frame_idx": 0,
                "detections": [
                    {"box": [0, 0, 1, 1], "score": 0.9, "class_id": CLASS_HAND, "class_name": "hand"},
                    {
                        "box": [1, 1, 2, 2],
                        "score": 0.8,
                        "class_id": CLASS_FIRST,
                        "class_name": "firstobject",
                    },
                ],
                "hf": [{"a": 0, "b": 1, "prob": 0.9}],
                "fs": [],
            },
            {
                "frame_idx": 1,
                "detections": [
                    {"box": [0, 0, 1, 1], "score": 0.9, "class_id": CLASS_HAND, "class_name": "hand"},
                    {
                        "box": [1, 1, 2, 2],
                        "score": 0.8,
                        "class_id": CLASS_FIRST,
                        "class_name": "firstobject",
                    },
                ],
                "hf": [{"a": 0, "b": 1, "prob": 0.85}],
                "fs": [],
            },
            {
                "frame_idx": 2,
                "detections": [
                    {"box": [0, 0, 1, 1], "score": 0.9, "class_id": CLASS_HAND, "class_name": "hand"},
                ],
                "hf": [],
                "fs": [],
            },
            {
                "frame_idx": 3,
                "detections": [
                    {"box": [0, 0, 1, 1], "score": 0.9, "class_id": CLASS_HAND, "class_name": "hand"},
                ],
                "hf": [],
                "fs": [],
            },
        ],
    }
    assert transicion_ocultacion_desde_json(pred)
    assert cumple_condiciones_hoi(
        {"hubo_objeto": True, "sigue_al_final": False, "motivo_alarma": "dudoso"},
        predicciones=pred,
    )


def test_json_hoi_sin_desaparicion_bloquea():
    pred = {
        "type": "video",
        "frames": [
            {
                "detections": [
                    {"class_id": CLASS_HAND, "class_name": "hand"},
                    {"class_id": CLASS_FIRST, "class_name": "firstobject"},
                ],
                "hf": [{"a": 0, "b": 1, "prob": 0.9}],
            },
            {
                "detections": [
                    {"class_id": CLASS_HAND, "class_name": "hand"},
                    {"class_id": CLASS_FIRST, "class_name": "firstobject"},
                ],
                "hf": [{"a": 0, "b": 1, "prob": 0.9}],
            },
        ],
    }
    assert not transicion_ocultacion_desde_json(pred)
    assert not cumple_condiciones_hoi(
        {"hubo_objeto": True, "sigue_al_final": False, "motivo_alarma": "dudoso"},
        predicciones=pred,
    )
