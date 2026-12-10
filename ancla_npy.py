"""Ancla de sesión desde poses_full.npy (muñecas C1 en keypoints 4 y 5).

Misma idea que el filtro C1/C2: en cada fotograma se elige la persona YOLO
cuya muñeca queda a ≤ `--ancla-distancia` de las muñecas del NPY.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tipos import PersonaCruda

# GuadIA / poses_full: 8 KP; muñecas en 4 (izq) y 5 (der).
POSE_MUNECA_IZQ, POSE_MUNECA_DER = 4, 5
# COCO en YOLO-pose.
YOLO_MUNECA_IZQ, YOLO_MUNECA_DER = 9, 10
YOLO_MUNECA_CONF = 0.20
NOMBRES_POSE = ("poses_full.npy", "poses_compat.npy", "poses.npy")


def resolver_ruta_poses(
    valor: Path | bool | None,
    frames_dir: Path | None = None,
    video: Path | None = None,
) -> Path | None:
    """Ruta del NPY. `True` o un directorio = buscar junto a los frames del clip.

    Si no hay NPY, devuelve None: el clip sigue sin ancla (pipeline de una persona).
    Solo aborta si se pide un archivo concreto inexistente o no hay base donde buscar.
    """
    if valor is None or valor is False:
        return None
    if valor is True:
        return _poses_del_clip(frames_dir, video)
    ruta = Path(valor)
    if ruta.is_dir():
        # En lote, cada carpeta de frames trae su propio NPY (no el padre).
        if frames_dir is not None:
            return _buscar_poses(frames_dir)
        # Vídeo suelto: sin carpeta de frames → sin ancla.
        return None
    if not ruta.is_file():
        raise SystemExit(f"No existe el archivo de poses {ruta}")
    # Archivo concreto: en lote, si el clip tiene su NPY local, se prefiere.
    if frames_dir is not None:
        local = _buscar_poses(frames_dir)
        if local is not None:
            return local
    return ruta


def _poses_del_clip(frames_dir: Path | None, video: Path | None) -> Path | None:
    if frames_dir is not None:
        return _buscar_poses(frames_dir)
    # Vídeo suelto: no hay NPY junto a frames → una persona, sin abortar.
    if video is not None:
        return None
    raise SystemExit(
        "--ancla-persona_auto_npy sin ruta necesita --frames/--carpeta-frames "
        "o una carpeta de lote con fotogramas"
    )


def cargar_poses(ruta: Path) -> np.ndarray:
    arr = np.load(str(ruta), allow_pickle=False)
    if arr.ndim != 3 or arr.shape[1] < 6 or arr.shape[2] < 2:
        raise SystemExit(
            f"poses_full inválido en {ruta}: se esperaba (T, ≥6, ≥2), llegó {arr.shape}"
        )
    return np.asarray(arr, dtype=np.float32)


def cargar_frames_meta(carpeta: Path) -> list[dict]:
    ruta = carpeta / "frames_meta.json"
    if not ruta.is_file():
        return []
    data = json.loads(ruta.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [row if isinstance(row, dict) else {} for row in data]
    if isinstance(data, dict):
        frames = data.get("frames") or data.get("items") or []
        if isinstance(frames, list):
            return [row if isinstance(row, dict) else {} for row in frames]
    return []


def indices_pose(
    n_frames: int,
    n_poses: int,
    frames_meta: list[dict] | None = None,
) -> list[int]:
    """Fila de poses_full por fotograma JPEG.

    Prioridad: `source_index` en frames_meta; si no, índice directo o
    remuestreo uniforme (p. ej. 3 fps JPEG ↔ 12 fps pose → 0,4,8…).
    """
    if n_frames <= 0:
        return []
    if frames_meta:
        salida = []
        for i in range(n_frames):
            meta = frames_meta[i] if i < len(frames_meta) else {}
            src = meta.get("source_index") if isinstance(meta, dict) else None
            if src is not None and str(src).strip() != "":
                salida.append(int(src))
            else:
                salida.append(_indice_uniforme(i, n_frames, n_poses))
        return [_clamp(idx, n_poses) for idx in salida]
    if n_poses == n_frames:
        return list(range(n_frames))
    return _indices_con_offset(n_frames, n_poses)


def munecas_sesion_px(
    poses: np.ndarray,
    fila: int,
    ancho: int,
    alto: int,
) -> list[tuple[float, float]]:
    """Muñecas 4 y 5 de una fila; coordenadas normalizadas → píxeles."""
    if fila < 0 or fila >= len(poses):
        return []
    puntos: list[tuple[float, float]] = []
    for slot in (POSE_MUNECA_IZQ, POSE_MUNECA_DER):
        x, y = float(poses[fila, slot, 0]), float(poses[fila, slot, 1])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if x == 0.0 and y == 0.0:
            continue
        if max(abs(x), abs(y)) <= 1.5:
            x, y = x * ancho, y * alto
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        puntos.append((x, y))
    return puntos


# Lock temporal: no saltar a un transeúnte aunque C1 encaje mejor un frame.
IOU_LOCK = 0.28
IOU_RECOVER = 0.12
HIST_MIN = 0.22
HIST_FUERTE = 0.40
MERGE_ANCHO_FRAC = 1.35


@dataclass
class _PistaID:
    """Pista multi-persona: ID estable; en merge se congela la apariencia."""

    id: int
    caja: tuple[int, int, int, int]
    hist: np.ndarray | None
    persona: PersonaCruda
    perdido: int = 0
    hist_estable: np.ndarray | None = None
    caja_estable: tuple[int, int, int, int] | None = None
    en_merge: bool = False
    # 1 si esta pista era la mejor C1 antes del merge; 0 si no.
    c1_aff: float = 0.0


@dataclass
class _EstadoAncla:
    """Compat: estado del sujeto anclado (plantilla pre-cruce)."""

    persona: PersonaCruda
    hist: np.ndarray | None = None
    rivales: list[tuple[int, int, int, int]] = field(default_factory=list)
    hist_rivales: list[np.ndarray | None] = field(default_factory=list)
    estable: PersonaCruda | None = None
    hist_estable: np.ndarray | None = None
    ambiguo: bool = False


def asignar_ids_persistentes(
    personas: list[list[PersonaCruda]],
    imagenes: list[np.ndarray] | None = None,
    iou_min: float = IOU_RECOVER,
    max_perdidos: int = 15,
    c1_por_frame: list[list[tuple[float, float]]] | None = None,
    max_px: float = 140.0,
    conf_muneca: float = YOLO_MUNECA_CONF,
) -> tuple[list[list[int | None]], dict[int, set[int]]]:
    """IDs estables para todas las detecciones (IoU + apariencia + muñecas).

    Si un blob es ambiguo (encaja con dos pistas), **ningún ID se reasigna** a
    esa detección: ambas pistas costeán con plantilla congelada. Así el ancla
    no hereda el ID del que cruza. `merges[frame]` = IDs que costeán en ese frame.
    Con `c1_por_frame`, tras un merge las muñecas de sesión refuerzan el split.
    """
    pistas: dict[int, _PistaID] = {}
    siguiente = 1
    ids_out: list[list[int | None]] = []
    merges: dict[int, set[int]] = {}

    for i, frame in enumerate(personas):
        imagen = imagenes[i] if imagenes and i < len(imagenes) else None
        session_pts = c1_por_frame[i] if c1_por_frame and i < len(c1_por_frame) else []
        if not frame:
            for pista in pistas.values():
                pista.perdido += 1
            pistas = {k: v for k, v in pistas.items() if v.perdido <= max_perdidos}
            ids_out.append([])
            continue

        hists = [_histograma_torso(imagen, p.caja) for p in frame]
        ids_frame: list[int | None] = [None] * len(frame)
        matched_t: set[int] = set()
        matched_j: set[int] = set()
        costeando: set[int] = set()

        # Ambiguo solo con UN blob YOLO que solapa ≥2 pistas (cruce real).
        # Con 2+ detecciones se resuelve por asignación óptima, no por merge.
        ambiguos_j: set[int] = set()
        ambiguos_t: set[int] = set()
        vivos = {tid: p for tid, p in pistas.items() if p.perdido <= 1}
        if len(frame) == 1 and len(vivos) >= 2:
            det = frame[0]
            hits = []
            ious_hit = []
            for tid, pista in vivos.items():
                ref = pista.caja_estable or pista.caja
                iou = _iou_cajas(ref, det.caja)
                # Pista ya perdida el frame anterior: exige solape fuerte.
                umbral = 0.22 if pista.perdido > 0 else 0.10
                if iou >= umbral:
                    hits.append(tid)
                    ious_hit.append(iou)
            anchos = [
                max(1.0, float((vivos[t].caja_estable or vivos[t].caja)[2]
                               - (vivos[t].caja_estable or vivos[t].caja)[0]))
                for t in hits
            ]
            ancho_det = float(det.caja[2] - det.caja[0])
            if len(hits) >= 2 and anchos and (
                ancho_det >= 1.15 * max(anchos)
                or ancho_det >= 0.75 * sum(anchos)
                or all(i >= IOU_LOCK for i in ious_hit)
            ):
                ambiguos_j.add(0)
                ambiguos_t.update(hits)

        for tid in ambiguos_t:
            pista = pistas[tid]
            if not pista.en_merge:
                pista.hist_estable = pista.hist
                pista.caja_estable = pista.caja
            pista.en_merge = True
            pista.perdido = 0
            costeando.add(tid)
            matched_t.add(tid)
        for j in ambiguos_j:
            matched_j.add(j)
            ids_frame[j] = None
            frame[j].track_id = None
        if costeando:
            merges[i] = set(costeando)

        # Asignación óptima 1-1 (evita que greedy deje el ancla en el que cruza).
        candidatos_t = [tid for tid in pistas if tid not in matched_t]
        candidatos_j = [j for j in range(len(frame)) if j not in matched_j]
        score_map: dict[tuple[int, int], float] = {}
        post_merge = any(p.en_merge for p in pistas.values())
        for tid in candidatos_t:
            pista = pistas[tid]
            ref_caja = pista.caja_estable if pista.en_merge and pista.caja_estable else pista.caja
            ref_hist = (
                pista.hist_estable
                if pista.en_merge and pista.hist_estable is not None
                else pista.hist
            )
            for j in candidatos_j:
                det = frame[j]
                iou = _iou_cajas(ref_caja, det.caja)
                hs = _corr_hist(ref_hist, hists[j])
                tam = _similitud_tamano(ref_caja, det.caja)
                mun = _distancia_munecas_yolo(pista.persona, det, YOLO_MUNECA_CONF)
                # Tras un cruce, IoU≈0 es normal (se intercambian de lado).
                if iou < 0.05 and hs < HIST_MIN:
                    continue
                if post_merge or pista.en_merge:
                    # Apariencia + muñecas; IoU solo no basta si se intercambian de lado.
                    sc = 2.8 * max(hs, 0.0) + 1.0 * iou + 1.0 * tam
                    if mun is not None and mun <= max_px:
                        sc += 1.5 * (1.0 - mun / max(max_px, 1.0))
                    # Afinidad C1 previa al merge: la pista que era C1 reclama el det C1.
                    if session_pts and pista.hist_estable is not None:
                        c1s = _score_persona(det, session_pts, max_px, conf_muneca)
                        if c1s > float("-inf") and getattr(pista, "c1_aff", 0.0) > 0.0:
                            sc += 2.0 * pista.c1_aff * max(0.0, 1.0 + c1s / max(max_px, 1.0))
                else:
                    sc = 2.8 * iou + 1.5 * max(hs, 0.0) + 0.7 * tam
                    if mun is not None and mun <= max_px:
                        sc += 1.0 * (1.0 - mun / max(max_px, 1.0))
                score_map[(tid, j)] = sc
        for tid, j in _asignacion_optima(candidatos_t, candidatos_j, score_map):
            matched_t.add(tid)
            matched_j.add(j)
            det = frame[j]
            pista = pistas[tid]
            pista.caja = tuple(int(v) for v in det.caja)
            pista.persona = det
            pista.perdido = 0
            pista.en_merge = False
            if hists[j] is not None:
                pista.hist = hists[j] if pista.hist is None else (0.7 * pista.hist + 0.3 * hists[j])
            pista.hist_estable = pista.hist
            pista.caja_estable = pista.caja
            ids_frame[j] = tid
            det.track_id = tid

        # Nuevas / recuperación por apariencia de pistas perdidas (no costeando).
        perdidas = {
            tid: p
            for tid, p in pistas.items()
            if tid not in matched_t and p.perdido > 0
        }
        for j, det in enumerate(frame):
            if j in matched_j:
                continue
            recuperada = _recuperar_pista(det, hists[j], perdidas)
            if recuperada is not None:
                tid = recuperada
                pista = pistas[tid]
                pista.caja = tuple(int(v) for v in det.caja)
                pista.persona = det
                pista.hist = hists[j] if hists[j] is not None else pista.hist_estable
                pista.hist_estable = pista.hist
                pista.caja_estable = pista.caja
                pista.en_merge = False
                pista.perdido = 0
                matched_t.add(tid)
                perdidas.pop(tid, None)
                ids_frame[j] = tid
                det.track_id = tid
                continue
            tid = siguiente
            siguiente += 1
            pistas[tid] = _PistaID(
                id=tid,
                caja=tuple(int(v) for v in det.caja),
                hist=hists[j],
                persona=det,
                hist_estable=hists[j],
                caja_estable=tuple(int(v) for v in det.caja),
            )
            ids_frame[j] = tid
            det.track_id = tid
            matched_t.add(tid)

        # Actualizar afinidad C1 (quién era el sujeto de sesión antes de un cruce).
        if session_pts and not costeando:
            mejores = []
            for tid in matched_t:
                if tid not in pistas:
                    continue
                sc = _score_persona(pistas[tid].persona, session_pts, max_px, conf_muneca)
                if sc > float("-inf"):
                    mejores.append((sc, tid))
            for pista in pistas.values():
                pista.c1_aff = 0.0
            if mejores:
                mejores.sort(reverse=True)
                pistas[mejores[0][1]].c1_aff = 1.0
                if len(mejores) >= 2 and mejores[0][0] - mejores[1][0] < 20.0:
                    # Empate ambiguo: no marcar a nadie.
                    pistas[mejores[0][1]].c1_aff = 0.0

        for tid, pista in list(pistas.items()):
            if tid not in matched_t:
                if pista.en_merge:
                    pista.en_merge = False
                pista.perdido += 1
        pistas = {k: v for k, v in pistas.items() if v.perdido <= max_perdidos}
        ids_out.append(ids_frame)

    return ids_out, merges


def filtrar_personas_por_poses(
    personas: list[list[PersonaCruda]],
    poses: np.ndarray,
    ancho: int,
    alto: int,
    max_px: float,
    indices: list[int] | None = None,
    conf_muneca: float = YOLO_MUNECA_CONF,
    iou_lock: float = IOU_LOCK,
    iou_recover: float = IOU_RECOVER,
    max_perdidos: int = 12,
    imagenes: list[np.ndarray] | None = None,
) -> tuple[list[list[PersonaCruda]], dict]:
    """Una persona por clip: IDs persistentes + ancla C1 (muñecas NPY).

    1. Se etiquetan todas las detecciones con `track_id` estable (las no ancladas
       se conservan solo para matching en cruces; el overlay no las pinta).
    2. La semilla C1/singleton fija el `ancla_id`.
    3. En cada frame se elige la detección con ese ID. Un merge que cubre el ID
       anclado no cambia el ID al rival; al separarse se recupera el mismo ID.
    """
    del iou_lock  # la continuidad la llevan los IDs
    n = len(personas)
    filas = indices if indices is not None else indices_pose(n, len(poses))
    if len(filas) != n:
        raise ValueError("indices de pose y personas tienen que tener el mismo largo")

    c1_por_frame = [munecas_sesion_px(poses, filas[i], ancho, alto) for i in range(n)]
    sin_munecas_c1 = sum(1 for pts in c1_por_frame if not pts)

    ids_por_frame, merges = asignar_ids_persistentes(
        personas,
        imagenes,
        iou_min=iou_recover,
        max_perdidos=max(max_perdidos, 15),
        c1_por_frame=c1_por_frame,
        max_px=max_px,
        conf_muneca=conf_muneca,
    )

    semilla_i, semilla = _buscar_semilla(personas, c1_por_frame, max_px, conf_muneca)
    if semilla_i is None or semilla is None:
        resumen = {
            "frames": n,
            "emparejados": 0,
            "sin_munecas_c1": sin_munecas_c1,
            "sin_match": n,
            "bloqueados": 0,
            "saltos_evitados": 0,
            "cruces_resueltos": 0,
            "semilla": None,
            "ancla_id": None,
            "max_px": float(max_px),
        }
        return [[] for _ in range(n)], resumen

    ancla_id = semilla.track_id
    if ancla_id is None:
        # Semilla en blob de merge: tomar el ID C1-compatible entre los cubiertos.
        cubiertos = merges.get(semilla_i) or set()
        ancla_id = _elegir_id_semilla_merge(
            personas[semilla_i],
            ids_por_frame[semilla_i],
            cubiertos,
            c1_por_frame[semilla_i],
            max_px,
            conf_muneca,
            imagenes[semilla_i] if imagenes else None,
        )
    if ancla_id is None:
        # Último recurso: primer ID del frame semilla.
        for tid in ids_por_frame[semilla_i]:
            if tid is not None:
                ancla_id = tid
                break
    if ancla_id is None and semilla_i in merges and merges[semilla_i]:
        ancla_id = min(merges[semilla_i])

    salida: list[list[PersonaCruda]] = [[] for _ in range(n)]
    emparejados_c1 = 0
    sin_match = 0
    bloqueados = 0
    saltos_evitados = 0
    cruces_resueltos = 0
    plantilla = _plantilla_id(personas, ids_por_frame, ancla_id, semilla_i, imagenes)

    for i in range(n):
        elegida, info = _elegir_por_id(
            ancla_id,
            personas[i],
            ids_por_frame[i],
            merges.get(i, set()),
            c1_por_frame[i],
            max_px,
            conf_muneca,
            plantilla,
            imagenes[i] if imagenes and i < len(imagenes) else None,
        )
        if elegida is None:
            sin_match += 1
            continue
        if info.get("c1"):
            emparejados_c1 += 1
        if info.get("salto_evitado"):
            saltos_evitados += 1
        if info.get("cruce_resuelto"):
            cruces_resueltos += 1
        if not info.get("merge"):
            plantilla = {
                "persona": elegida,
                "hist": _histograma_torso(
                    imagenes[i] if imagenes and i < len(imagenes) else None, elegida.caja
                ),
            }
        salida[i] = [elegida]
        bloqueados += 1

    resumen = {
        "frames": n,
        "emparejados": emparejados_c1,
        "sin_munecas_c1": sin_munecas_c1,
        "sin_match": sin_match,
        "bloqueados": bloqueados,
        "saltos_evitados": saltos_evitados,
        "cruces_resueltos": cruces_resueltos,
        "semilla": semilla_i,
        "ancla_id": ancla_id,
        "max_px": float(max_px),
    }
    return salida, resumen


def _asignacion_optima(
    tids: list[int],
    dets: list[int],
    score_map: dict[tuple[int, int], float],
) -> list[tuple[int, int]]:
    """Asignación 1-1 que maximiza la suma de scores (n típico ≤ 5).

    Solo considera emparejamientos **completos** (todo tid o todo det con score).
    Si no hay ninguno, cae a greedy. Así no se prefieren 2 pares malos frente a
    1 par bueno (que provocaba swaps de identidad).
    """
    import itertools

    if not tids or not dets:
        return []

    def _mejor_completo(filas: list[int], cols_pool: list[int]) -> list[tuple[int, int]] | None:
        mejor_total = float("-inf")
        mejor: list[tuple[int, int]] | None = None
        for cols in itertools.permutations(cols_pool, len(filas)):
            pares = list(zip(filas, cols))
            if any(p not in score_map for p in pares):
                continue
            total = sum(score_map[p] for p in pares)
            if total > mejor_total:
                mejor_total = total
                mejor = pares
        return mejor

    if len(tids) <= len(dets):
        completo = _mejor_completo(tids, dets)
    else:
        # Más pistas que dets: permutar pistas sobre dets fijos.
        mejor_total = float("-inf")
        completo = None
        for rows in itertools.permutations(tids, len(dets)):
            pares = list(zip(rows, dets))
            if any(p not in score_map for p in pares):
                continue
            total = sum(score_map[p] for p in pares)
            if total > mejor_total:
                mejor_total = total
                completo = pares
    if completo:
        return completo

    pares = sorted(((sc, t, j) for (t, j), sc in score_map.items()), reverse=True)
    usados_t: set[int] = set()
    usados_j: set[int] = set()
    salida: list[tuple[int, int]] = []
    for sc, t, j in pares:
        if t in usados_t or j in usados_j:
            continue
        usados_t.add(t)
        usados_j.add(j)
        salida.append((t, j))
    return salida


def _recuperar_pista(
    det: PersonaCruda,
    hist: np.ndarray | None,
    perdidas: dict[int, _PistaID],
) -> int | None:
    if not perdidas:
        return None
    mejor_tid = None
    mejor = -1.0
    for tid, pista in perdidas.items():
        ref_hist = pista.hist_estable if pista.hist_estable is not None else pista.hist
        ref_caja = pista.caja_estable if pista.caja_estable is not None else pista.caja
        hs = _corr_hist(ref_hist, hist)
        iou = _iou_cajas(ref_caja, det.caja)
        tam = _similitud_tamano(ref_caja, det.caja)
        if hs < HIST_MIN and iou < IOU_RECOVER:
            continue
        sc = 2.0 * max(hs, 0.0) + 1.5 * iou + 1.0 * tam
        if sc > mejor:
            mejor = sc
            mejor_tid = tid
    return mejor_tid if mejor >= 0.55 else None


def _plantilla_id(
    personas: list[list[PersonaCruda]],
    ids_por_frame: list[list[int | None]],
    ancla_id: int | None,
    semilla_i: int,
    imagenes: list[np.ndarray] | None,
) -> dict:
    if ancla_id is None:
        return {}
    for i in range(semilla_i, -1, -1):
        for persona, tid in zip(personas[i], ids_por_frame[i]):
            if tid == ancla_id:
                img = imagenes[i] if imagenes and i < len(imagenes) else None
                return {"persona": persona, "hist": _histograma_torso(img, persona.caja)}
    for i in range(semilla_i, len(personas)):
        for persona, tid in zip(personas[i], ids_por_frame[i]):
            if tid == ancla_id:
                img = imagenes[i] if imagenes and i < len(imagenes) else None
                return {"persona": persona, "hist": _histograma_torso(img, persona.caja)}
    return {}


def _elegir_id_semilla_merge(
    frame: list[PersonaCruda],
    ids_frame: list[int | None],
    cubiertos: set[int],
    session_pts: list[tuple[float, float]],
    max_px: float,
    conf_muneca: float,
    imagen: np.ndarray | None,
) -> int | None:
    del frame, ids_frame, imagen
    if not cubiertos:
        return None
    # Sin hist previo: el menor ID cubierto es estable y reproducible.
    if session_pts:
        return min(cubiertos)
    return min(cubiertos)


def _elegir_por_id(
    ancla_id: int | None,
    frame: list[PersonaCruda],
    ids_frame: list[int | None],
    merge_ids: set[int],
    session_pts: list[tuple[float, float]],
    max_px: float,
    conf_muneca: float,
    plantilla: dict,
    imagen: np.ndarray | None,
) -> tuple[PersonaCruda | None, dict]:
    if ancla_id is None or not frame:
        return None, {}

    for persona, tid in zip(frame, ids_frame):
        if tid == ancla_id:
            c1_ok = (
                _score_persona(persona, session_pts, max_px, conf_muneca) > float("-inf")
                if session_pts
                else False
            )
            return persona, {"c1": c1_ok, "salto_evitado": False, "cruce_resuelto": False, "merge": False}

    # Merge que cubre el ID anclado: se muestra el blob sin cambiar de ID.
    if ancla_id in merge_ids:
        blobs = [p for p, tid in zip(frame, ids_frame) if tid is None] or list(frame)
        blob = max(blobs, key=lambda p: (p.caja[2] - p.caja[0]) * (p.caja[3] - p.caja[1]))
        return blob, {"c1": False, "salto_evitado": True, "cruce_resuelto": False, "merge": True}

    # ID ausente: no adoptar otro ID. Solo recuperar si una detección nueva
    # encaja con la plantilla del ancla (y no con un rival ya etiquetado).
    ref = plantilla.get("persona")
    hist_ref = plantilla.get("hist")
    if ref is None:
        return None, {"c1": False, "salto_evitado": False, "cruce_resuelto": False}

    candidatas = []
    for persona, tid in zip(frame, ids_frame):
        if tid is not None and tid != ancla_id:
            # Otra pista identificada: no es el ancla.
            continue
        iou = _iou_cajas(ref.caja, persona.caja)
        hist = _histograma_torso(imagen, persona.caja)
        hs = _corr_hist(hist_ref, hist)
        mun = _distancia_munecas_yolo(ref, persona, conf_muneca)
        if iou < IOU_RECOVER and hs < HIST_FUERTE and (mun is None or mun > max_px):
            continue
        sc = 2.6 * iou + 2.4 * max(hs, 0.0) + 0.8 * _similitud_tamano(ref.caja, persona.caja)
        if mun is not None and mun <= max_px:
            sc += 1.6 * (1.0 - mun / max(max_px, 1.0))
        candidatas.append((sc, persona, hs))
    if not candidatas:
        return None, {"c1": False, "salto_evitado": bool(frame), "cruce_resuelto": False}
    sc, persona, hs = max(candidatas, key=lambda row: row[0])
    c1_ok = (
        _score_persona(persona, session_pts, max_px, conf_muneca) > float("-inf")
        if session_pts
        else False
    )
    persona.track_id = ancla_id
    return persona, {
        "c1": c1_ok,
        "salto_evitado": True,
        "cruce_resuelto": True,
        "merge": False,
    }


def _buscar_semilla(
    personas: list[list[PersonaCruda]],
    c1_por_frame: list[list[tuple[float, float]]],
    max_px: float,
    conf_muneca: float,
) -> tuple[int | None, PersonaCruda | None]:
    """Semilla: C1 claro (2 muñecas + margen) preferido; singleton temprano vs C1 tardío."""
    c1_i, c1_p = _primera_semilla_c1(personas, c1_por_frame, max_px, conf_muneca, exigir_dos=True)
    if c1_i is None:
        c1_i, c1_p = _primera_semilla_c1(
            personas, c1_por_frame, max_px, conf_muneca, exigir_dos=False
        )
    single_i, single_p = None, None
    for i, frame in enumerate(personas):
        if len(frame) == 1:
            single_i, single_p = i, frame[0]
            break
    if c1_i is not None and single_i is not None:
        if single_i < c1_i:
            # C1 tardío: solo si la trayectoria IoU-lock conecta singleton → C1.
            # No comparar cajas de frames lejanos (pueden solapar sin ser la misma).
            if _misma_trayectoria(personas, single_i, c1_i, single_p, c1_p):
                return c1_i, c1_p
            return single_i, single_p
        return c1_i, c1_p
    if c1_i is not None:
        return c1_i, c1_p
    if single_i is not None:
        return single_i, single_p
    return None, None


def _primera_semilla_c1(
    personas: list[list[PersonaCruda]],
    c1_por_frame: list[list[tuple[float, float]]],
    max_px: float,
    conf_muneca: float,
    exigir_dos: bool,
) -> tuple[int | None, PersonaCruda | None]:
    """Primera fila C1 usable. Con 2 muñecas exige margen claro frente al 2.º candidato."""
    margen_min = 20.0  # diferencia de score (= −px); evita 1 muñeca ambigua en un cruce
    for i, frame in enumerate(personas):
        pts = c1_por_frame[i]
        if not frame or not pts:
            continue
        if exigir_dos and len(pts) < 2:
            continue
        ranked = sorted(
            (
                (_score_persona(persona, pts, max_px, conf_muneca), persona)
                for persona in frame
            ),
            key=lambda row: row[0],
            reverse=True,
        )
        if not ranked or ranked[0][0] == float("-inf"):
            continue
        if len(ranked) >= 2 and ranked[1][0] > float("-inf"):
            if ranked[0][0] - ranked[1][0] < margen_min and (exigir_dos or len(pts) < 2):
                continue
        return i, ranked[0][1]
    return None, None


def _misma_trayectoria(
    personas: list[list[PersonaCruda]],
    inicio: int,
    fin: int,
    origen: PersonaCruda,
    destino: PersonaCruda,
) -> bool:
    """True si se puede ir de origen a destino con IoU ≥ lock (no solapes débiles)."""
    prev = origen
    paso = 1 if fin >= inicio else -1
    for i in range(inicio + paso, fin + paso, paso):
        mejores = []
        for persona in personas[i]:
            iou = _iou_cajas(prev.caja, persona.caja)
            if iou >= IOU_LOCK:
                mejores.append((iou, persona))
        if not mejores:
            return False
        prev = max(mejores, key=lambda row: row[0])[1]
    return _iou_cajas(prev.caja, destino.caja) >= IOU_LOCK


def _seguir_estado(
    estado: _EstadoAncla,
    candidatas: list[PersonaCruda],
    session_pts: list[tuple[float, float]],
    max_px: float,
    conf_muneca: float,
    iou_lock: float,
    iou_recover: float,
    imagen: np.ndarray | None,
) -> tuple[_EstadoAncla | None, dict]:
    if not candidatas:
        return None, {}

    ref = estado.estable if (estado.ambiguo and estado.estable is not None) else estado.persona
    hist_ref = estado.hist_estable if (estado.ambiguo and estado.hist_estable is not None) else estado.hist
    recuperando = bool(estado.ambiguo and len(candidatas) >= 2)

    filas: list[tuple[float, float, float, PersonaCruda, bool, np.ndarray | None]] = []
    c1_puro: list[tuple[float, PersonaCruda]] = []
    for persona in candidatas:
        iou = _iou_cajas(ref.caja, persona.caja)
        munecas = _distancia_munecas_yolo(ref, persona, conf_muneca)
        hist = _histograma_torso(imagen, persona.caja)
        hs = _corr_hist(hist_ref, hist)
        c1_score = (
            _score_persona(persona, session_pts, max_px, conf_muneca)
            if session_pts
            else float("-inf")
        )
        c1_ok = c1_score > float("-inf")
        rival = _es_rival(persona, iou, hs, estado, hist=hist)
        # Tras un cruce, IoU contra el blob fusionado engaña: abre por apariencia
        # y por continuidad espacial con el estado estable previo al merge.
        compatible = (not rival) and (
            iou >= iou_recover
            or (recuperando and hs >= HIST_FUERTE and not _aparienta_mejor_al_rival(hist, hs, estado))
            or (
                recuperando
                and munecas is not None
                and munecas <= max_px
                and hs >= HIST_MIN
                and not _aparienta_mejor_al_rival(hist, hs, estado)
            )
            or (recuperando and iou >= 0.05 and hs >= HIST_MIN and _similitud_tamano(ref.caja, persona.caja) >= 0.55)
        )
        if not compatible:
            if c1_ok and not rival:
                c1_puro.append((c1_score, persona))
            continue
        score = _score_continuidad(iou, hs, munecas, max_px, ref, persona, c1_ok, iou_lock, recuperando)
        if recuperando and _aparienta_mejor_al_rival(hist, hs, estado):
            score -= 2.0
        filas.append((score, iou, hs, persona, c1_ok, hist))

    if not filas:
        # Fusión: una sola caja que engorda. Se mantiene el blob pero no la plantilla.
        if len(candidatas) == 1 and (
            _parece_fusion(ref, candidatas[0], hist_ref, imagen) or estado.ambiguo
        ):
            fusion = candidatas[0]
            return (
                _EstadoAncla(
                    persona=fusion,
                    hist=estado.hist,
                    # Cajas de rivales quedan obsoletas en el cruce; se conservan
                    # solo los histos para discriminar al separarse.
                    rivales=[],
                    hist_rivales=list(estado.hist_rivales),
                    estable=estado.estable or estado.persona,
                    hist_estable=estado.hist_estable if estado.hist_estable is not None else estado.hist,
                    ambiguo=True,
                ),
                {"c1": False, "salto_evitado": False, "cruce_resuelto": False},
            )
        # Recuperación post-cruce: sin filtro espacial de rivales (posiciones viejas).
        if recuperando:
            recuperadas = _candidatos_recuperacion(
                candidatas, ref, hist_ref, session_pts, max_px, conf_muneca, estado, imagen
            )
            if recuperadas:
                filas = recuperadas
            else:
                return None, {"c1": False, "salto_evitado": bool(c1_puro), "cruce_resuelto": False}
        else:
            return None, {"c1": False, "salto_evitado": bool(c1_puro), "cruce_resuelto": False}

    score, iou, hs, persona, c1_ok, hist = max(filas, key=lambda row: row[0])
    salto = False
    if c1_puro:
        mejor_c1 = max(c1_puro, key=lambda row: row[0])[1]
        if mejor_c1 is not persona and _iou_cajas(ref.caja, mejor_c1.caja) < iou_recover:
            salto = True
    # Si gana alguien muy parecido al rival y poco al sujeto, se descarta.
    if _parece_el_rival(persona, hist, iou, hs, estado) and len(filas) > 1:
        alternativas = [row for row in filas if row[3] is not persona]
        if alternativas:
            score, iou, hs, persona, c1_ok, hist = max(alternativas, key=lambda row: row[0])
            salto = True

    rivales = [tuple(int(v) for v in p.caja) for p in candidatas if p is not persona]
    hist_riv = [_histograma_torso(imagen, p.caja) for p in candidatas if p is not persona]
    ambiguo = (
        len(candidatas) == 1
        and (_parece_fusion(ref, persona, hist_ref, imagen) or estado.ambiguo)
    )
    if ambiguo:
        estable = estado.estable or estado.persona
        hist_estable = estado.hist_estable if estado.hist_estable is not None else estado.hist
        hist_keep = estado.hist
        # No actualizar rivales espaciales con el blob mezclado.
        rivales = []
        hist_riv = list(estado.hist_rivales)
    else:
        estable = persona
        hist_estable = hist if hist is not None else estado.hist_estable
        hist_keep = hist if hist is not None else estado.hist

    return (
        _EstadoAncla(
            persona=persona,
            hist=hist_keep,
            rivales=rivales,
            hist_rivales=hist_riv,
            estable=estable,
            hist_estable=hist_estable,
            ambiguo=ambiguo,
        ),
        {
            "c1": c1_ok,
            "salto_evitado": salto,
            "cruce_resuelto": bool(recuperando and not ambiguo),
        },
    )


def _score_continuidad(
    iou: float,
    hs: float,
    munecas: float | None,
    max_px: float,
    ref: PersonaCruda,
    persona: PersonaCruda,
    c1_ok: bool,
    iou_lock: float,
    recuperando: bool,
) -> float:
    score = 2.6 * iou + 2.4 * max(0.0, hs)
    if munecas is not None and munecas <= max_px:
        score += 1.6 * (1.0 - munecas / max(max_px, 1.0))
    score += 0.8 * _similitud_tamano(ref.caja, persona.caja)
    if c1_ok:
        score += 0.8
    if iou >= iou_lock:
        score += 0.5
    if recuperando:
        # En el split post-cruce, priorizar caja/tamaño previos al merge.
        score += 1.4 * iou
        score += 1.0 * _similitud_tamano(ref.caja, persona.caja)
        if hs >= HIST_FUERTE:
            score += 1.0
    return score


def _candidatos_recuperacion(
    candidatas: list[PersonaCruda],
    ref: PersonaCruda,
    hist_ref: np.ndarray | None,
    session_pts: list[tuple[float, float]],
    max_px: float,
    conf_muneca: float,
    estado: _EstadoAncla,
    imagen: np.ndarray | None,
) -> list[tuple[float, float, float, PersonaCruda, bool, np.ndarray | None]]:
    """Tras un merge YOLO, reasocia sin IoU de rivales (coordenadas obsoletas)."""
    filas: list[tuple[float, float, float, PersonaCruda, bool, np.ndarray | None]] = []
    for persona in candidatas:
        iou = _iou_cajas(ref.caja, persona.caja)
        munecas = _distancia_munecas_yolo(ref, persona, conf_muneca)
        hist = _histograma_torso(imagen, persona.caja)
        hs = _corr_hist(hist_ref, hist)
        if _aparienta_mejor_al_rival(hist, hs, estado) and iou < IOU_RECOVER:
            continue
        if iou < 0.05 and hs < HIST_MIN and (munecas is None or munecas > max_px):
            continue
        c1_ok = (
            _score_persona(persona, session_pts, max_px, conf_muneca) > float("-inf")
            if session_pts
            else False
        )
        score = _score_continuidad(
            iou, hs, munecas, max_px, ref, persona, c1_ok, IOU_LOCK, True
        )
        if _aparienta_mejor_al_rival(hist, hs, estado):
            score -= 2.5
        filas.append((score, iou, hs, persona, c1_ok, hist))
    return filas


def _parece_fusion(
    prev: PersonaCruda,
    cand: PersonaCruda,
    hist_prev: np.ndarray | None,
    imagen: np.ndarray | None,
) -> bool:
    ancho_prev = max(1.0, float(prev.caja[2] - prev.caja[0]))
    ancho_cand = float(cand.caja[2] - cand.caja[0])
    if ancho_cand >= MERGE_ANCHO_FRAC * ancho_prev:
        return True
    hist = _histograma_torso(imagen, cand.caja)
    hs = _corr_hist(hist_prev, hist)
    if hs >= 0.0 and hs < HIST_MIN and _iou_cajas(prev.caja, cand.caja) >= IOU_RECOVER:
        return True
    return False


def _es_rival(
    persona: PersonaCruda,
    iou_track: float,
    hs_track: float,
    estado: _EstadoAncla,
    hist: np.ndarray | None = None,
) -> bool:
    """¿Es el otro cuerpo del frame anterior?

    Tras un merge/cruce las cajas rivales quedan obsoletas (solapan al sujeto
    al separarse). En ese caso solo se discrimina por apariencia.
    """
    if estado.ambiguo:
        return _aparienta_mejor_al_rival(hist, hs_track, estado) and iou_track < IOU_RECOVER

    if estado.rivales:
        iou_rival = max((_iou_cajas(persona.caja, r) for r in estado.rivales), default=0.0)
        # Solo rival espacial si encaja claramente mejor con el rival que con el track.
        if iou_rival >= IOU_LOCK and iou_rival > iou_track + 0.15:
            return True
        if iou_rival >= 0.50 and iou_track < IOU_RECOVER:
            return True

    if _aparienta_mejor_al_rival(hist, hs_track, estado) and iou_track < IOU_RECOVER:
        return True
    return False


def _aparienta_mejor_al_rival(
    hist: np.ndarray | None,
    hs_track: float,
    estado: _EstadoAncla,
) -> bool:
    if hist is None or not estado.hist_rivales:
        return False
    mejor_rival = max((_corr_hist(hr, hist) for hr in estado.hist_rivales), default=-1.0)
    return mejor_rival >= HIST_FUERTE and mejor_rival > hs_track + 0.10


def _parece_el_rival(
    persona: PersonaCruda,
    hist: np.ndarray | None,
    iou_track: float,
    hs_track: float,
    estado: _EstadoAncla,
) -> bool:
    if _aparienta_mejor_al_rival(hist, hs_track, estado) and iou_track < IOU_LOCK:
        return True
    if not estado.rivales:
        return False
    iou_rival = max((_iou_cajas(persona.caja, r) for r in estado.rivales), default=0.0)
    return iou_rival >= IOU_LOCK and iou_rival > iou_track + 0.20


def _similitud_tamano(a, b) -> float:
    aw = max(1.0, float(a[2] - a[0]))
    bw = max(1.0, float(b[2] - b[0]))
    ah = max(1.0, float(a[3] - a[1]))
    bh = max(1.0, float(b[3] - b[1]))
    return 0.5 * (1.0 - min(abs(aw - bw) / aw, 1.0)) + 0.5 * (1.0 - min(abs(ah - bh) / ah, 1.0))


def _histograma_torso(imagen: np.ndarray | None, caja) -> np.ndarray | None:
    if imagen is None or caja is None:
        return None
    try:
        import cv2
    except ImportError:
        return None
    x1, y1, x2, y2 = (int(v) for v in caja)
    h, w = imagen.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    dy = int(0.12 * (y2 - y1))
    recorte = imagen[y1 + dy : y2, x1:x2]
    if recorte.size == 0:
        return None
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def _corr_hist(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    try:
        import cv2
    except ImportError:
        return float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))))
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


def _mejor_c1(
    candidatas: list[PersonaCruda],
    session_pts: list[tuple[float, float]],
    max_px: float,
    conf_muneca: float,
) -> tuple[PersonaCruda | None, float]:
    mejor: PersonaCruda | None = None
    mejor_score = float("-inf")
    for persona in candidatas:
        score = _score_persona(persona, session_pts, max_px, conf_muneca)
        if score > mejor_score:
            mejor_score = score
            mejor = persona
    return mejor, mejor_score


def _iou_cajas(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union else 0.0


def _distancia_munecas_yolo(
    a: PersonaCruda, b: PersonaCruda, umbral: float
) -> float | None:
    pa = _munecas_yolo(a, umbral)
    pb = _munecas_yolo(b, umbral)
    if not pa or not pb:
        return None
    total = 0.0
    n = 0
    for ax, ay in pa:
        total += min(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5 for bx, by in pb)
        n += 1
    return total / n if n else None


def _buscar_poses(carpeta: Path) -> Path | None:
    for nombre in NOMBRES_POSE:
        ruta = carpeta / nombre
        if ruta.is_file():
            return ruta
    return None


def _stride(n_frames: int, n_poses: int) -> int | None:
    if n_frames <= 0 or n_poses <= 0:
        return None
    stride = max(1, int(round(n_poses / n_frames)))
    if abs(stride * n_frames - n_poses) <= stride:
        return stride
    return None


def _indices_con_offset(n_frames: int, n_poses: int) -> list[int]:
    """Remuestreo uniforme con stride fijo (offset 0). Afinar con `elegir_offset_munecas`."""
    stride = _stride(n_frames, n_poses)
    if stride is None:
        return [_indice_uniforme(i, n_frames, n_poses) for i in range(n_frames)]
    return [_clamp(i * stride, n_poses) for i in range(n_frames)]


def elegir_offset_munecas(poses: np.ndarray, n_frames: int) -> list[int]:
    """Entre desfases 0..stride-1, elige el que más filas con muñeca finita aporta."""
    n_poses = len(poses)
    stride = _stride(n_frames, n_poses)
    if stride is None:
        return [_indice_uniforme(i, n_frames, n_poses) for i in range(n_frames)]
    mejor_idxs: list[int] | None = None
    mejor_score = (-1, -1)  # (n_finitas, -offset)
    for offset in range(stride):
        idxs = [_clamp(offset + i * stride, n_poses) for i in range(n_frames)]
        finitas = sum(1 for idx in idxs if _fila_con_muneca(poses, idx))
        score = (finitas, -offset)
        if score > mejor_score:
            mejor_score = score
            mejor_idxs = idxs
    return mejor_idxs or [_clamp(i * stride, n_poses) for i in range(n_frames)]


def _fila_con_muneca(poses: np.ndarray, fila: int) -> bool:
    if fila < 0 or fila >= len(poses):
        return False
    for slot in (POSE_MUNECA_IZQ, POSE_MUNECA_DER):
        x, y = float(poses[fila, slot, 0]), float(poses[fila, slot, 1])
        if np.isfinite(x) and np.isfinite(y) and not (x == 0.0 and y == 0.0):
            return True
    return False


def _indice_uniforme(i: int, n_frames: int, n_poses: int) -> int:
    if n_poses <= 0:
        return 0
    if n_frames <= 1:
        return 0
    # JPEG a 3 fps sobre pose a 12 fps → stride 4 (0, 4, 8, …).
    stride = _stride(n_frames, n_poses)
    if stride is not None:
        return _clamp(i * stride, n_poses)
    return _clamp(int(round(i * (n_poses - 1) / (n_frames - 1))), n_poses)


def _clamp(idx: int, n_poses: int) -> int:
    if n_poses <= 0:
        return 0
    return max(0, min(int(idx), n_poses - 1))


def _munecas_yolo(persona: PersonaCruda, umbral: float) -> list[tuple[float, float]]:
    kp = persona.keypoints
    if kp is None or len(kp) <= YOLO_MUNECA_DER:
        return []
    pts = []
    for indice in (YOLO_MUNECA_IZQ, YOLO_MUNECA_DER):
        if float(kp[indice][2]) < umbral:
            continue
        x, y = float(kp[indice][0]), float(kp[indice][1])
        if np.isfinite(x) and np.isfinite(y):
            pts.append((x, y))
    return pts


def _score_persona(
    persona: PersonaCruda,
    session_pts: list[tuple[float, float]],
    max_px: float,
    conf_muneca: float,
) -> float:
    yolo = _munecas_yolo(persona, conf_muneca)
    if not yolo:
        return float("-inf")
    total = 0.0
    matched = False
    for sx, sy in session_pts:
        dist = min(((px - sx) ** 2 + (py - sy) ** 2) ** 0.5 for px, py in yolo)
        if np.isfinite(dist) and dist <= max_px:
            total += -dist
            matched = True
    return total if matched else float("-inf")
