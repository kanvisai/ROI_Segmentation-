"""Orquesta las fases 0 a 7. Un fallo no fabrica un objeto ni un éxito a medias."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from alarma import leer_alarma
from cache import cargar, volcar
from config import Config
from decision import decidir
from filtros import filtrar_frame
from pose import preparar
from tracker import seguir
from tipos import MascaraCruda, PersonaCruda, Pista

VERSION = "zeroshot-0.1.0"


def procesar(
    personas: list[list[PersonaCruda]],
    tiempos: list[float],
    mascaras: list[list[MascaraCruda]] | None,
    cfg: Config | None = None,
    imagenes: list[np.ndarray] | None = None,
    segmentacion_ok: bool = True,
) -> dict:
    cfg = cfg or Config()
    if len(tiempos) != len(personas):
        raise ValueError("tiempos y personas tienen que tener el mismo largo")
    if mascaras is None:
        mascaras = [[] for _ in personas]
        segmentacion_ok = False
    if len(mascaras) != len(personas):
        raise ValueError("mascaras y personas tienen que tener el mismo largo")
    poses = preparar(personas, tiempos, cfg)
    candidatos = [
        filtrar_frame(
            mascaras[i],
            poses[i],
            cfg,
            None if imagenes is None else imagenes[i],
        )
        for i in range(len(poses))
    ]
    pistas = seguir(poses, candidatos, cfg) if segmentacion_ok else []
    decision = decidir(poses, pistas, segmentacion_ok)
    forma = _forma_frame(imagenes, mascaras)
    alarma = leer_alarma(poses, pistas, decision, cfg, forma_frame=forma)
    from risk_action import evaluar_risk_action

    return _resultado(
        cfg,
        decision,
        alarma,
        pistas,
        segmentacion_ok,
        None,
        risk_action=evaluar_risk_action(poses, cfg),
    )


def procesar_frames(
    frames: list[np.ndarray],
    cfg: Config | None = None,
    tiempos: list[float] | None = None,
    pesos_pose: str | Path | None = None,
    video: str | Path | None = None,
    dispositivo: str = "cpu",
    cache_dir: str | Path | None = None,
    clip_id: str = "clip",
    salida: str | Path | None = None,
    nombres: list[str] | None = None,
    ancla_poses_npy: str | Path | None = None,
    ancla_distancia: float | None = None,
    segmentador=None,
    liberar_al_final: bool = True,
) -> dict:
    """Fases 1 y 2 en vivo. Si YOLO o SAM 3 fallan, la respuesta es no fiable."""
    from memoria import liberar_cuda

    cfg = cfg or Config()
    tiempos = tiempos or [i / 12.0 for i in range(len(frames))]
    propio = False
    try:
        try:
            from yolo_pose import detectar_personas, pesos_pose_por_defecto

            pesos = pesos_pose or pesos_pose_por_defecto()
            if not Path(pesos).is_file():
                raise FileNotFoundError(f"no están los pesos de pose en {pesos}")
            personas = detectar_personas(frames, pesos, dispositivo=dispositivo, conf=cfg.conf_mano)
            if ancla_poses_npy is not None:
                personas = _aplicar_ancla_npy(
                    personas,
                    frames,
                    Path(ancla_poses_npy),
                    ancla_distancia if ancla_distancia is not None else cfg.ancla_muneca_max_px,
                    clip_id,
                )
        except Exception as exc:
            _fotogramas(salida, frames, nombres=nombres)
            return _fallo(cfg, f"pose: {exc}")
        poses = preparar(personas, tiempos, cfg)
        try:
            from segmentador import SegmentadorSam3

            if segmentador is None:
                segmentador = SegmentadorSam3(cfg)
                propio = True
            mascaras = segmentador.segmentar(frames, poses, video=video)
            if len(mascaras) < len(frames):
                mascaras = mascaras + [[] for _ in range(len(frames) - len(mascaras))]
            mascaras = mascaras[: len(frames)]
            ok = True
        except Exception as exc:
            if cache_dir:
                guardar_cache(cache_dir, clip_id, personas, tiempos, [[] for _ in frames], cfg, False)
            decision = decidir(poses, [], False)
            alarma = leer_alarma(poses, [], decision, cfg)
            _fotogramas(salida, frames, poses, nombres=nombres, decision=decision)
            from risk_action import evaluar_risk_action

            return _resultado(
                cfg,
                decision,
                alarma,
                [],
                False,
                f"sam3: {exc}",
                risk_action=evaluar_risk_action(poses, cfg),
            )
        if cache_dir:
            guardar_cache(cache_dir, clip_id, personas, tiempos, mascaras, cfg, ok)
        resultado = procesar(personas, tiempos, mascaras, cfg, frames, segmentacion_ok=ok)
        # Solo dibujar máscaras que pasan el filtro (no pantalón/ropa rechazada).
        _fotogramas(
            salida,
            frames,
            poses,
            _mascaras_visibles(mascaras, poses, frames, cfg),
            nombres,
            resultado,
        )
        return resultado
    finally:
        if propio and segmentador is not None:
            try:
                segmentador.cerrar()
            except Exception:
                pass
        if liberar_al_final:
            liberar_cuda()


def procesar_seguro(**kwargs) -> dict:
    try:
        if "frames" in kwargs:
            return procesar_frames(**kwargs)
        return procesar(**kwargs)
    except Exception as exc:
        cfg = kwargs.get("cfg") or Config()
        return _fallo(cfg, str(exc))


def _aplicar_ancla_npy(
    personas: list[list[PersonaCruda]],
    frames: list[np.ndarray],
    ruta_poses: Path,
    max_px: float,
    clip_id: str,
) -> list[list[PersonaCruda]]:
    from ancla_npy import (
        cargar_frames_meta,
        cargar_poses,
        filtrar_personas_por_poses,
        indices_pose,
    )

    if not frames:
        return personas
    alto, ancho = int(frames[0].shape[0]), int(frames[0].shape[1])
    poses_arr = cargar_poses(ruta_poses)
    meta = cargar_frames_meta(ruta_poses.parent)
    if meta:
        filas = indices_pose(len(personas), len(poses_arr), meta)
    else:
        from ancla_npy import elegir_offset_munecas

        filas = elegir_offset_munecas(poses_arr, len(personas))
    filtradas, resumen = filtrar_personas_por_poses(
        personas,
        poses_arr,
        ancho,
        alto,
        float(max_px),
        indices=filas,
        imagenes=frames,
    )
    print(
        f"ancla-npy {clip_id}: bloqueados={resumen.get('bloqueados', resumen['emparejados'])}/"
        f"{resumen['frames']} c1={resumen['emparejados']} "
        f"sin_c1={resumen['sin_munecas_c1']} sin_match={resumen['sin_match']} "
        f"saltos_evitados={resumen.get('saltos_evitados', 0)} "
        f"cruces={resumen.get('cruces_resueltos', 0)} "
        f"semilla={resumen.get('semilla')} ancla_id={resumen.get('ancla_id')} "
        f"max_px={resumen['max_px']} archivo={ruta_poses}"
    )
    return filtradas


def guardar_cache(directorio, clip_id, personas, tiempos, mascaras, cfg, segmentacion_ok=True):
    return volcar(directorio, clip_id, tiempos, personas, mascaras, cfg.hash(), segmentacion_ok)


def desde_cache(directorio, clip_id, cfg: Config | None = None, imagenes=None) -> dict:
    cfg = cfg or Config()
    personas, mascaras, tiempos, ok, _hash = cargar(directorio, clip_id)
    return procesar(personas, tiempos, mascaras, cfg, imagenes, segmentacion_ok=ok)


def _forma_frame(imagenes, mascaras) -> tuple[int, int] | None:
    """(alto, ancho) del fotograma para el gate de borde en alarma."""
    if imagenes:
        for img in imagenes:
            if img is not None and getattr(img, "shape", None) is not None and len(img.shape) >= 2:
                return int(img.shape[0]), int(img.shape[1])
    if mascaras:
        for grupo in mascaras:
            for cruda in grupo or []:
                mascara = getattr(cruda, "mascara", None)
                if mascara is not None and getattr(mascara, "shape", None) is not None:
                    return int(mascara.shape[0]), int(mascara.shape[1])
    return None


def _fotogramas(salida, frames, poses=None, mascaras=None, nombres=None, decision=None) -> None:
    if not salida or not frames:
        return
    from dibujo import guardar_fotogramas

    guardar_fotogramas(salida, frames, poses, mascaras, nombres, decision)


def _mascaras_visibles(mascaras, poses, frames, cfg) -> list[list[MascaraCruda]]:
    """Máscaras aceptadas por el filtro; evita pintar pantalón/ropa en los JPEG."""
    from filtros import filtrar_frame

    salida: list[list[MascaraCruda]] = []
    for i, pose in enumerate(poses or []):
        crudas = mascaras[i] if mascaras and i < len(mascaras) else []
        imagen = frames[i] if frames and i < len(frames) else None
        aceptados = filtrar_frame(crudas, pose, cfg, imagen)
        salida.append(
            [
                MascaraCruda(
                    mascara=candidato.mascara,
                    lado=candidato.lado,
                    origen=candidato.origen,
                    score=candidato.score,
                )
                for candidato in aceptados
            ]
        )
    if mascaras and len(salida) < len(mascaras):
        salida.extend([[] for _ in range(len(mascaras) - len(salida))])
    return salida


_CLAVES = {
    "fiable": "reliable",
    "parametros": "parameters",
    "manos": "hands",
    "hubo_objeto": "had_object",
    "sigue_al_final": "present_at_end",
    "alarma": "alarm",
    "motivo_alarma": "alarm_reason",
    "objetos": "objects",
    "por_frame": "per_frame",
    "izquierda": "left",
    "derecha": "right",
    "estado": "state",
    "confianza": "confidence",
    "motivo": "reason",
    "abierta": "open",
    "lado": "side",
    "co_movimiento": "co_motion",
    "linea": "timeline",
    "origen": "origin",
    "predicho": "predicted",
    "centro": "center",
    "contacto": "contact",
    "caja": "box",
    "n_fiables": "n_reliable",
    "confianza_deteccion": "detection_confidence",
}

_VALORES = {
    "izquierda": "left",
    "derecha": "right",
    "sujeta": "holding",
    "vacia": "empty",
    "no_fiable": "unreliable",
    "no_visible": "not_visible",
    "sostener": "sustain",
    "retirar": "dismiss",
    "sin_cambio": "unchanged",
    "oculto_en_cuerpo": "hidden_on_body",
    "sale_de_escena": "exits_frame",
    "en_contenedor": "inside_container",
    "mano_vacia": "empty_hand",
    "sigue_en_mano": "still_in_hand",
    "separado_visible": "separated_and_visible",
    "sin_torso": "no_torso",
    "dudoso": "uncertain",
    "track_confirmado": "confirmed_track",
    "sin_objeto": "no_object",
    "mano_abierta": "open_hand",
    "sin_muneca": "no_wrist",
    "segmentacion": "segmentation",
    "sam3_puntos": "sam3_points",
    "sam3_texto": "sam3_text",
    "puntos": "points",
    "texto": "text",
}

_CLAVES_DE_VALOR = {"estado", "alarma", "motivo_alarma", "motivo", "lado", "origen", "prompt"}


def traducir(dato, clave: str | None = None):
    """Pasa a inglés las etiquetas del JSON. El texto libre, como un error, se queda igual."""
    if isinstance(dato, dict):
        return {_CLAVES.get(k, k): traducir(v, k) for k, v in dato.items()}
    if isinstance(dato, list):
        return [traducir(v, clave) for v in dato]
    if isinstance(dato, str) and clave in _CLAVES_DE_VALOR:
        return _VALORES.get(dato, dato)
    return dato


def a_json(resultado: dict) -> str:
    return json.dumps(traducir(resultado), ensure_ascii=True, indent=2)


def _resultado(
    cfg,
    decision,
    alarma,
    pistas: list[Pista],
    ok: bool,
    error: str | None,
    risk_action: dict | None = None,
) -> dict:
    return {
        "version": VERSION,
        "fiable": bool(ok) and error is None and not any(
            mano["estado"] == "no_fiable" for mano in decision["manos"].values()
        ),
        "error": error,
        "parametros": {"config_hash": cfg.hash(), "prompt": cfg.prompt, "fallback_used": error is not None or not ok},
        "manos": decision["manos"],
        "hubo_objeto": decision["hubo_objeto"],
        "sigue_al_final": decision["sigue_al_final"],
        "alarma": alarma["alarma"],
        "motivo_alarma": alarma["motivo"],
        "risk_action": risk_action or {"hand_risk_action": "false"},
        "objetos": [_objeto(pista) for pista in pistas if pista.estado == "confirmada"],
        "por_frame": decision["por_frame"],
    }


def _objeto(pista: Pista) -> dict:
    vistas = pista.vistas()
    return {
        "id": pista.id,
        "lado": pista.lado,
        "confianza": round(float(np_mean_contacto(pista)), 4),
        "co_movimiento": None if pista.co_movimiento is None else round(float(pista.co_movimiento), 4),
        "confianza_deteccion": _score_medio(vistas),
        "n_visible": len(vistas),
        "linea": [
            {
                "frame": obs.frame,
                "t": obs.t,
                "lado": obs.lado,
                "origen": obs.origen,
                "predicho": obs.predicho,
                "centro": [round(float(obs.centro[0]), 2), round(float(obs.centro[1]), 2)],
                "contacto": round(float(obs.contacto), 4),
                "confianza_deteccion": None if obs.score is None else round(float(obs.score), 4),
                "caja": None if obs.caja is None else list(obs.caja),
            }
            for obs in pista.observaciones
        ],
    }


def _score_medio(vistas) -> float | None:
    scores = [float(obs.score) for obs in vistas if obs.score is not None]
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def np_mean_contacto(pista: Pista) -> float:
    vistas = pista.vistas()
    if not vistas:
        return 0.0
    return sum(obs.contacto for obs in vistas) / len(vistas)


def _fallo(cfg: Config, mensaje: str) -> dict:
    vacia = {"estado": "no_fiable", "track_id": None, "confianza": 0.0, "motivo": "segmentacion"}
    return {
        "version": VERSION,
        "fiable": False,
        "error": mensaje,
        "parametros": {"config_hash": cfg.hash(), "prompt": cfg.prompt, "fallback_used": True},
        "manos": {"izquierda": dict(vacia), "derecha": dict(vacia)},
        "hubo_objeto": False,
        "sigue_al_final": False,
        "alarma": "sin_cambio",
        "motivo_alarma": "no_fiable",
        "risk_action": {"hand_risk_action": "false"},
        "objetos": [],
        "por_frame": [],
    }
