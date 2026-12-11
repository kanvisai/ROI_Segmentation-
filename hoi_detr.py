"""Puente a HOI-DETR (https://github.com/AhmadDarKhalil/HOI-DETR) para el riesgo.

Roles del paper/demo (class_id): hand=0, firstobject=1, secondobject=2.
Las interacciones `hf` son hand → 1st object.

Sin checkpoint Co-DETR (mmcv/torch distintos al stack SAM3), la puerta usa el
mismo criterio sobre el resultado del pipeline: hubo 1.er objeto en mano y
después deja de verse. Si hay un JSON exportado por el demo de HOI-DETR, se
usa para confirmar esa transición.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Esquema del demo HOI-DETR (demo/predictions_io.py).
CLASS_HAND = 0
CLASS_FIRST = 1
CLASS_SECOND = 2
CLASS_NAMES = ("hand", "firstobject", "secondobject")

HOI_DETR_REPO = "https://github.com/AhmadDarKhalil/HOI-DETR"
HOI_DETR_ARXIV = "https://arxiv.org/abs/2606.17384"

# Motivos que el flag no debe pisar (ES + EN).
MOTIVOS_PROTEGIDOS = frozenset(
    {
        "sale_de_escena",
        "exits_frame",
        "en_contenedor",
        "inside_container",
    }
)


def motivo_protegido(resultado: dict) -> bool:
    motivo = str(resultado.get("motivo_alarma") or resultado.get("alarm_reason") or "")
    return motivo in MOTIVOS_PROTEGIDOS


def hubo_primer_objeto(resultado: dict) -> bool:
    """Hubo objeto en la mano (1st object / had_object)."""
    if "hubo_objeto" in resultado:
        return bool(resultado.get("hubo_objeto"))
    if "had_object" in resultado:
        return bool(resultado.get("had_object"))
    return False


def objeto_deja_de_verse(resultado: dict) -> bool:
    """El 1.er objeto ya no está visible al final (not present_at_end)."""
    if "sigue_al_final" in resultado:
        return not bool(resultado.get("sigue_al_final"))
    if "present_at_end" in resultado:
        return not bool(resultado.get("present_at_end"))
    return False


def cargar_predicciones(ruta: str | Path) -> dict[str, Any] | None:
    """Lee un JSON exportado por demo/demo.py o demo/demo_video.py de HOI-DETR."""
    path = Path(ruta)
    if not path.is_file():
        return None
    datos = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(datos, dict):
        return None
    return datos


def transicion_ocultacion_desde_json(pred: dict[str, Any]) -> bool:
    """True si hay hf (hand→1st) temprano y el 1.er objeto desaparece al final."""
    frames = _frames_de_pred(pred)
    if len(frames) < 2:
        return False
    hubo_hf = False
    for fr in frames:
        if _tiene_hf(fr):
            hubo_hf = True
            break
    if not hubo_hf:
        return False
    # Último tercio: sin firstobject (o sin hf) → dejó de verse.
    cola = frames[max(1, (2 * len(frames)) // 3) :]
    return not any(_tiene_firstobject(fr) and _tiene_hf(fr) for fr in cola)


def cumple_condiciones_hoi(
    resultado: dict,
    predicciones: dict[str, Any] | None = None,
) -> bool:
    """Las tres condiciones a la vez (+ JSON HOI-DETR si se aporta)."""
    if motivo_protegido(resultado):
        return False
    if not hubo_primer_objeto(resultado):
        return False
    if not objeto_deja_de_verse(resultado):
        return False
    if predicciones is not None and not transicion_ocultacion_desde_json(predicciones):
        return False
    return True


def _frames_de_pred(pred: dict[str, Any]) -> list[dict]:
    if pred.get("type") == "video" and isinstance(pred.get("frames"), list):
        return [f for f in pred["frames"] if isinstance(f, dict)]
    if pred.get("type") == "image" and isinstance(pred.get("images"), list):
        return [im for im in pred["images"] if isinstance(im, dict)]
    if isinstance(pred.get("frames"), list):
        return [f for f in pred["frames"] if isinstance(f, dict)]
    return []


def _tiene_hf(frame: dict) -> bool:
    hf = frame.get("hf") or []
    return isinstance(hf, list) and len(hf) > 0


def _tiene_firstobject(frame: dict) -> bool:
    dets = frame.get("detections") or []
    if not isinstance(dets, list):
        return False
    for d in dets:
        if not isinstance(d, dict):
            continue
        if d.get("class_id") == CLASS_FIRST or str(d.get("class_name") or "") == "firstobject":
            return True
    return False
