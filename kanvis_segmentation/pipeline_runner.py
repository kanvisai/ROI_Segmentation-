"""Run the zeroshot SAM3 ROI pipeline on a local session layout."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import Settings, load_settings
from .contracts import (
    rpc_status_from_tracking,
    slim_tracking_payload_for_storage,
    summarize_tracking_for_c3,
)
from .refs import overlap_half_counts, overlap_half_indices
from .session_anchor import (
    evaluate_sam3_wrist_gate,
    load_frames_meta,
    load_poses,
    pose_row_index,
)

IMAGEN_EXTS = {".jpg", ".jpeg", ".png"}

# Motivos del detector zeroshot → final_state del contrato Kanvis.
_MOTIVO_A_FINAL = {
    "oculto_en_cuerpo": "disappeared",
    "hidden_on_body": "disappeared",
    "sigue_en_mano": "in_hand",
    "still_in_hand": "in_hand",
    "mano_vacia": "no_hands",
    "empty_hand": "no_hands",
    "sale_de_escena": "exits_frame",
    "exits_frame": "exits_frame",
    "separado_visible": "separated_and_visible",
    "separated_and_visible": "separated_and_visible",
    "dudoso": "uncertain",
    "uncertain": "uncertain",
    "no_fiable": "no_data",
    "sin_torso": "no_data",
    "sin_cambio": "uncertain",
}


@dataclass
class SegmentationResult:
    status: str
    tracking: dict[str, Any]
    review: dict[str, Any]
    error_message: str = ""
    tracking_ref: str = ""


def _fps_from_meta(chunk_dir: Path, default: int = 12) -> int:
    meta = chunk_dir / "meta.json"
    if meta.is_file():
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            for key in ("fps", "video_fps", "sample_fps"):
                if data.get(key):
                    return max(1, int(float(data[key])))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return default


def cargar_carpeta_frames(carpeta: Path) -> tuple[list[np.ndarray], list[int]]:
    """Lee jpg/png ordenados; índices de origen = orden en carpeta."""
    rutas = sorted(
        p for p in Path(carpeta).iterdir() if p.is_file() and p.suffix.lower() in IMAGEN_EXTS
    )
    frames: list[np.ndarray] = []
    origins: list[int] = []
    for i, ruta in enumerate(rutas):
        img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if img is None:
            continue
        frames.append(img)
        origins.append(i)
    return frames, origins


def load_chunk_frames(chunk_dir: Path) -> tuple[list[np.ndarray], list[int]]:
    frames_dir = chunk_dir / "frames"
    if frames_dir.is_dir():
        return cargar_carpeta_frames(frames_dir)
    return cargar_carpeta_frames(chunk_dir)


def _pose_npy_path(chunk_dir: Path) -> Path | None:
    for name in ("poses_full.npy", "poses_compat.npy", "poses.npy"):
        ruta = chunk_dir / name
        if ruta.is_file():
            return ruta
    return None


def _rows_for_chunk(chunk_dir: Path) -> dict[str, Any]:
    fr, orig = load_chunk_frames(chunk_dir)
    meta_rows = load_frames_meta(chunk_dir)
    origins: list[int] = []
    metas: list[dict] = []
    for i, _img in enumerate(fr):
        meta_row = meta_rows[i] if i < len(meta_rows) else {}
        origins.append(pose_row_index(int(orig[i]) if i < len(orig) else i, meta_row))
        metas.append(meta_row)
    return {
        "frames": fr,
        "origin": origins,
        "metas": metas,
        "poses": load_poses(chunk_dir),
        "pose_npy": _pose_npy_path(chunk_dir),
        "fps": _fps_from_meta(chunk_dir, 12),
        "chunk_dir": chunk_dir,
    }


def load_local_bundle(
    session_root: Path,
    chunk_stems: tuple[str, ...],
    settings: Settings | None = None,
    span: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = settings or load_settings()
    span = dict(span or {})
    loaded: dict[str, dict[str, Any]] = {}
    present: list[str] = []
    poses_by_chunk: dict[str, np.ndarray] = {}
    pose_npy_by_chunk: dict[str, Path] = {}
    fps = 12
    for stem in chunk_stems:
        chunk_dir = session_root / stem
        if not chunk_dir.is_dir():
            continue
        rows = _rows_for_chunk(chunk_dir)
        if not rows["frames"]:
            continue
        loaded[stem] = rows
        present.append(stem)
        fps = rows["fps"] or fps
        if rows["poses"] is not None:
            poses_by_chunk[stem] = rows["poses"]
        if rows["pose_npy"] is not None:
            pose_npy_by_chunk[stem] = rows["pose_npy"]

    frames: list[np.ndarray] = []
    origin: list[int] = []
    chunk_names: list[str] = []
    metas: list[dict] = []
    frames_used: dict[str, list[int]] = {}
    overlap_info: dict[str, Any] = {}

    if span.get("span_mode") == "overlap_half":
        left = str(span.get("overlap_left") or (chunk_stems[0] if chunk_stems else ""))
        right = str(span.get("overlap_right") or (chunk_stems[1] if len(chunk_stems) > 1 else ""))
        ratio = float(span.get("overlap_ratio") if span.get("overlap_ratio") is not None else 0.5)
        if left not in loaded or right not in loaded:
            raise FileNotFoundError(
                f"overlap_half missing chunks left={left} right={right} present={present}"
            )
        n_left = len(loaded[left]["frames"])
        n_right = len(loaded[right]["frames"])
        k_left, k_right = overlap_half_counts(n_left, n_right, ratio)
        left_idx, right_idx = overlap_half_indices(n_left, n_right, ratio)
        print(
            f"  overlap_half stems={left}+{right} ratio={ratio:.4f} "
            f"k_left={k_left}/{n_left} k_right={k_right}/{n_right} "
            f"frames={k_left + k_right}"
        )
        frames_used = {"left": left_idx, "right": right_idx}
        poses_l = poses_by_chunk.get(left)
        poses_r = poses_by_chunk.get(right)
        pk_left, pk_right = overlap_half_counts(
            0 if poses_l is None else len(poses_l),
            0 if poses_r is None else len(poses_r),
            ratio,
        )
        overlap_info = {
            "left": left,
            "right": right,
            "ratio": ratio,
            "k_left": k_left,
            "k_right": k_right,
            "n_left": n_left,
            "n_right": n_right,
            "poses_k_left": pk_left,
            "poses_k_right": pk_right,
        }
        for i in left_idx:
            frames.append(loaded[left]["frames"][i])
            origin.append(loaded[left]["origin"][i])
            chunk_names.append(left)
            metas.append(loaded[left]["metas"][i])
        for i in right_idx:
            frames.append(loaded[right]["frames"][i])
            origin.append(loaded[right]["origin"][i])
            chunk_names.append(right)
            metas.append(loaded[right]["metas"][i])
    else:
        for stem in present:
            rows = loaded[stem]
            for i, img in enumerate(rows["frames"]):
                frames.append(img)
                origin.append(rows["origin"][i])
                chunk_names.append(stem)
                metas.append(rows["metas"][i])

    if not frames:
        raise FileNotFoundError(f"no frames in {session_root} chunks={chunk_stems}")
    height, width = frames[0].shape[:2]
    anchor_stem = present[0] if present else ""
    return {
        "frames": frames,
        "frames_origin": origin,
        "frame_chunk_names": chunk_names,
        "frames_meta": metas,
        "poses_by_chunk": poses_by_chunk,
        "pose_npy": pose_npy_by_chunk.get(anchor_stem),
        "fps": fps,
        "width": width,
        "height": height,
        "chunks": present,
        "wrist_match_max_px": settings.wrist_match_max_px,
        "span_spec": span.get("span_spec") or "",
        "p1_motion_stem": span.get("p1_motion_stem") or "",
        "frames_used": frames_used,
        "overlap": overlap_info,
    }


def _attach_span_fields(tracking: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    out = dict(tracking)
    if bundle.get("span_spec"):
        out["span_spec"] = bundle["span_spec"]
    if bundle.get("p1_motion_stem"):
        out["p1_motion_stem"] = bundle["p1_motion_stem"]
    if bundle.get("frames_used"):
        out["frames_used"] = bundle["frames_used"]
    if bundle.get("overlap"):
        out["overlap"] = bundle["overlap"]
    return out


def skipped_payload(*, reason: str, hands_visible: bool = False) -> dict[str, Any]:
    return {
        "final_state": "no_hands",
        "hands_visible": hands_visible,
        "session_person_anchor": "wrist_c1",
        "skip_reason": reason,
        "objects": [],
        "containers": [],
    }


def _hands_visible(resultado: dict[str, Any]) -> bool:
    manos = resultado.get("manos") or {}
    for mano in manos.values():
        if not isinstance(mano, dict):
            continue
        estado = str(mano.get("estado") or "")
        if estado and estado not in {"no_fiable", "vacia", "empty"}:
            return True
    return bool(resultado.get("hubo_objeto"))


def _final_state(resultado: dict[str, Any]) -> str:
    if not resultado.get("fiable", True) and resultado.get("error"):
        return "no_data"
    motivo = str(resultado.get("motivo_alarma") or "")
    return _MOTIVO_A_FINAL.get(motivo, motivo or "no_data")


def resultado_a_tracking(resultado: dict[str, Any], *, anchored: bool) -> dict[str, Any]:
    """Traduce la salida zeroshot al tracking slim del contrato Kanvis."""
    from pipeline import traducir

    en = traducir(resultado)
    objects = []
    for obj in en.get("objects") or resultado.get("objetos") or []:
        if not isinstance(obj, dict):
            continue
        objects.append(
            {
                "id": obj.get("id"),
                "side": obj.get("side") or obj.get("lado"),
                "confidence": obj.get("confidence") or obj.get("confianza"),
                "category": "objeto",
                "label": "objeto",
            }
        )
    tracking: dict[str, Any] = {
        "final_state": _final_state(resultado),
        "hands_visible": _hands_visible(resultado),
        "session_person_anchor": "wrist_c1" if anchored else None,
        "alarm": en.get("alarm") or resultado.get("alarma"),
        "alarm_reason": en.get("alarm_reason") or resultado.get("motivo_alarma"),
        "had_object": bool(resultado.get("hubo_objeto")),
        "present_at_end": bool(resultado.get("sigue_al_final")),
        "reliable": bool(resultado.get("fiable")),
        "risk_action": resultado.get("risk_action") or {"hand_risk_action": "false"},
        "objects": objects,
        "containers": [],
        "parameters": en.get("parameters") or resultado.get("parametros") or {},
    }
    if resultado.get("error"):
        tracking["error"] = str(resultado["error"])
    return tracking


def run_sam3_on_bundle(
    bundle: dict[str, Any],
    settings: Settings | None = None,
    work_dir: Path | None = None,
    detectores=None,
) -> SegmentationResult:
    settings = settings or load_settings()
    work_dir = Path(work_dir or settings.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    scratch = work_dir / "out"
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)

    metas = bundle.get("frames_meta") or []
    ok_gate, visibles, total = evaluate_sam3_wrist_gate(
        metas,
        min_frames=settings.min_wrist_visible_frames,
        min_fraction=settings.min_wrist_visible_fraction,
        umbral=settings.min_wrist_conf,
    )
    if metas and not ok_gate:
        tracking = skipped_payload(
            reason=f"wrist_gate visibles={visibles}/{total}",
            hands_visible=False,
        )
        tracking = _attach_span_fields(tracking, bundle)
        tracking = slim_tracking_payload_for_storage(tracking)
        return SegmentationResult(
            status="skipped",
            tracking=tracking,
            review=summarize_tracking_for_c3(tracking),
            error_message=tracking["skip_reason"],
        )

    from config import Config
    from main import aplicar_with_risk_action
    from pipeline import procesar_frames

    cfg = Config()
    cfg.ancla_muneca_max_px = float(settings.wrist_match_max_px)
    cfg.risk_action_n_frames = max(1, int(settings.risk_action_n_frames))
    cfg.risk_action_max_drift = float(settings.risk_action_max_drift)
    dispositivo = "cuda"
    try:
        import torch

        if not torch.cuda.is_available():
            dispositivo = "cpu"
    except Exception:
        dispositivo = "cpu"

    segmentador = None
    if detectores is not None:
        segmentador = getattr(detectores, "segmentador", detectores)

    try:
        resultado = procesar_frames(
            bundle["frames"],
            cfg=cfg,
            tiempos=[i / float(bundle.get("fps") or 12) for i in range(len(bundle["frames"]))],
            dispositivo=dispositivo,
            clip_id="chunk",
            salida=None,
            ancla_poses_npy=bundle.get("pose_npy"),
            ancla_distancia=float(settings.wrist_match_max_px),
            segmentador=segmentador,
            liberar_al_final=segmentador is None,
        )
        if settings.with_risk_action:
            hoi_pred = None
            if settings.hoi_detr_json is not None:
                from hoi_detr import cargar_predicciones

                hoi_pred = cargar_predicciones(settings.hoi_detr_json)
            resultado = aplicar_with_risk_action(resultado, hoi_predicciones=hoi_pred)
    except Exception as exc:
        return SegmentationResult(
            status="error",
            tracking={},
            review=summarize_tracking_for_c3({}),
            error_message=str(exc) or exc.__class__.__name__,
        )

    tracking = resultado_a_tracking(resultado, anchored=bool(bundle.get("pose_npy") or bundle.get("poses_by_chunk")))
    tracking = _attach_span_fields(tracking, bundle)
    tracking = slim_tracking_payload_for_storage(tracking)
    if resultado.get("error") and not resultado.get("fiable"):
        status = "error"
        err = str(resultado.get("error") or "pipeline failed")
    else:
        status = rpc_status_from_tracking(tracking)
        err = tracking.get("skip_reason") or ""
    return SegmentationResult(
        status=status,
        tracking=tracking,
        review=summarize_tracking_for_c3(tracking),
        error_message=err if status != "ok" else "",
    )


def run_local_session(
    session_root: Path,
    chunk_stem: str,
    span_spec: str = "single",
    settings: Settings | None = None,
    work_dir: Path | None = None,
    detectores=None,
) -> SegmentationResult:
    from .refs import parse_overlap_half, parse_span_spec, p1_overlap_stem

    settings = settings or load_settings()
    overlap = parse_overlap_half(span_spec)
    span: dict[str, Any] = {"span_spec": span_spec}
    if overlap:
        left, right, ratio = overlap
        stems = (left, right)
        span.update(
            {
                "span_mode": "overlap_half",
                "overlap_left": left,
                "overlap_right": right,
                "overlap_ratio": ratio,
                "p1_motion_stem": p1_overlap_stem(left, right),
            }
        )
    else:
        stems = parse_span_spec(span_spec, chunk_stem)
        span["p1_motion_stem"] = chunk_stem
    bundle = load_local_bundle(Path(session_root), stems, settings, span=span)
    return run_sam3_on_bundle(bundle, settings, work_dir=work_dir, detectores=detectores)
