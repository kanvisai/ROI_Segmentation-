"""SAM 3 guiado por la palma. Si no puede segmentar, no inventa un objeto."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import Config
from prompts import frame_ancla_por_lado, prompts_de_frame
from tipos import FramePose, MascaraCruda

OBJ_ID = {"izquierda": 1, "derecha": 2}


class SegmentadorSam3:
    def __init__(self, cfg: Config, version: str | None = None):
        self.cfg = cfg
        self.version = version or cfg.version_sam
        self._predictor = None

    def disponible(self) -> bool:
        try:
            import sam3  # noqa: F401
        except ImportError:
            return False
        return True

    def segmentar(
        self,
        frames: list[np.ndarray],
        poses: list[FramePose],
        video: str | Path | None = None,
    ) -> list[list[MascaraCruda]]:
        vacio = [[] for _ in frames]
        if not frames:
            return vacio
        predictor = self._cargar()
        ruta = Path(video) if video else _video_temporal(frames)
        temporal = video is None
        try:
            return self._correr(predictor, ruta, poses, frames[0].shape[:2])
        finally:
            if temporal and ruta.is_file():
                ruta.unlink()
            self.cerrar()

    def _cargar(self):
        if self._predictor is not None:
            return self._predictor
        import inspect
        import traceback

        from sam3.model_builder import build_sam3_predictor

        kwargs = dict(version=self.version, compile=False, async_loading_frames=False)
        if self.version == "sam3.1":
            kwargs.update(use_fa3=False, use_rope_real=True, warm_up=False)
        try:
            predictor = build_sam3_predictor(**kwargs)
        except Exception as exc:
            texto = f"{exc}\n{traceback.format_exc()}".lower()
            if any(k in texto for k in ("401", "403", "gated", "authorized", "access")):
                raise RuntimeError(
                    "SAM 3 no autorizó el checkpoint. Acepta la licencia en Hugging Face "
                    "y ejecuta `hf auth login`."
                ) from exc
            raise
        original = predictor.model.init_state
        parametros = inspect.signature(original).parameters
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parametros.values()):
            validos = set(parametros)

            def init_state(*args, **kw):
                return original(*args, **{k: v for k, v in kw.items() if k in validos})

            predictor.model.init_state = init_state
        if hasattr(predictor, "default_output_prob_thresh"):
            predictor.default_output_prob_thresh = self.cfg.umbral_sam
        self._predictor = predictor
        return predictor

    def cerrar(self) -> None:
        """Quita el modelo de la GPU. El siguiente clip carga el suyo desde cero."""
        from memoria import liberar_cuda

        predictor = self._predictor
        self._predictor = None
        if predictor is None:
            liberar_cuda()
            return
        try:
            if hasattr(predictor, "shutdown"):
                predictor.shutdown()
        except Exception:
            pass
        modelo = getattr(predictor, "model", None)
        if modelo is not None:
            try:
                modelo.cpu()
            except Exception:
                pass
            predictor.model = None
            del modelo
        del predictor
        liberar_cuda()

    def _correr(self, predictor, video: Path, poses: list[FramePose], shape) -> list[list[MascaraCruda]]:
        alta = predictor.handle_request(
            dict(
                type="start_session",
                resource_path=str(video),
                offload_video_to_cpu=True,
                offload_state_to_cpu=True,
            )
        )
        session_id = alta["session_id"]
        try:
            if self.cfg.prompt == "texto":
                predictor.handle_request(
                    dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,
                        text=self.cfg.texto_generico,
                        output_prob_thresh=self.cfg.umbral_sam,
                    )
                )
                crudas = _propagar(predictor, session_id, self.cfg, shape, lado="")
                return _asignar_por_palma(crudas, poses)
            semillas = frame_ancla_por_lado(poses, self.cfg)
            if not semillas:
                return [[] for _ in poses]
            alto, ancho = shape
            for lado, frame_index in semillas.items():
                prompt = next(
                    p for p in prompts_de_frame(poses[frame_index], self.cfg) if p["lado"] == lado
                )
                # SAM estira el fotograma a un cuadrado. Las coordenadas tienen
                # que ir en fracción del fotograma original, no en píxeles.
                puntos = [[x / ancho, y / alto] for x, y in prompt["points"]]
                predictor.handle_request(
                    dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=frame_index,
                        points=puntos,
                        point_labels=prompt["point_labels"],
                        obj_id=OBJ_ID[lado],
                        rel_coordinates=True,
                    )
                )
            mascaras = _propagar(
                predictor,
                session_id,
                self.cfg,
                shape,
                por_id=True,
                inicio=min(semillas.values()),
            )
            puntuar_con_tracker(mascaras, _scores_tracker(predictor, session_id), semillas)
            return mascaras
        finally:
            try:
                predictor.handle_request(dict(type="close_session", session_id=session_id))
            except Exception:
                pass


def _propagar(predictor, session_id, cfg, shape, lado="", por_id=False, inicio=None):
    pedido = dict(
        type="propagate_in_video",
        session_id=session_id,
        propagation_direction="both",
        output_prob_thresh=cfg.umbral_sam,
    )
    # Sin este índice, el tracker de puntos no tiene fotograma de salida y
    # SAM 3 responde que no recibió ningún prompt.
    if inicio is not None:
        pedido["start_frame_index"] = int(inicio)
    flujo = predictor.handle_stream_request(pedido)
    por_frame: dict[int, list[MascaraCruda]] = {}
    n = 0
    for respuesta in flujo:
        indice = int(respuesta["frame_index"])
        n = max(n, indice + 1)
        por_frame[indice] = _parsear(respuesta.get("outputs") or {}, shape, lado, por_id)
    return [por_frame.get(i, []) for i in range(n)]


def _scores_tracker(predictor, session_id) -> dict[int, dict[int, float]]:
    """Probabilidad de presencia del tracker por fotograma y objeto.

    Con prompts de puntos, `out_probs` vale siempre 1,0: SAM 3 lo fija al añadir
    el objeto. La señal útil es la del tracker en cada fotograma propagado, que
    SAM 3 guarda como logit.
    """
    try:
        estado = predictor._get_session(session_id)["state"]
        por_frame = estado["tracker_metadata"]["obj_id_to_tracker_score_frame_wise"]
    except Exception:
        return {}
    salida: dict[int, dict[int, float]] = {}
    for frame, scores in dict(por_frame).items():
        if not scores:
            continue
        salida[int(frame)] = {int(k): _sigmoide(float(v)) for k, v in dict(scores).items()}
    return salida


def _sigmoide(logit: float) -> float:
    return float(1.0 / (1.0 + np.exp(-logit)))


def puntuar_con_tracker(
    mascaras: list[list[MascaraCruda]],
    scores: dict[int, dict[int, float]],
    semillas: dict[str, int],
) -> None:
    """Sustituye el 1,0 fijo de SAM 3 por la presencia que estima el tracker.

    En el fotograma del prompt el tracker también vale 1,0 por construcción;
    ahí se usa la mediana del resto de fotogramas de ese mismo objeto.
    """
    if not scores:
        return
    for lado, obj_id in OBJ_ID.items():
        semilla = semillas.get(lado)
        propios = [
            scores[f][obj_id]
            for f in scores
            if f != semilla and obj_id in scores[f]
        ]
        mediana = float(np.median(propios)) if propios else None
        for frame, grupo in enumerate(mascaras):
            for cruda in grupo:
                if cruda.lado != lado:
                    continue
                if frame == semilla:
                    cruda.score = mediana
                elif obj_id in scores.get(frame, {}):
                    cruda.score = scores[frame][obj_id]
                else:
                    cruda.score = None


def _parsear(outputs: dict, shape, lado: str, por_id: bool) -> list[MascaraCruda]:
    if "out_obj_ids" not in outputs:
        return []
    ids = np.asarray(outputs["out_obj_ids"]).astype(np.int64).reshape(-1)
    mascaras = np.asarray(outputs["out_binary_masks"])
    if mascaras.dtype != np.bool_:
        mascaras = mascaras > 0
    probs = outputs.get("out_probs")
    probs = None if probs is None else np.asarray(probs, dtype=float).reshape(-1)
    alto, ancho = shape
    salida = []
    inverso = {v: k for k, v in OBJ_ID.items()}
    for i, obj_id in enumerate(ids):
        score = float(probs[i]) if probs is not None and i < probs.size else None
        mascara = np.asarray(mascaras[i])
        if mascara.ndim == 3:
            mascara = mascara[0]
        mascara = mascara.astype(bool)
        if mascara.shape != (alto, ancho):
            mascara = _reescalar(mascara, ancho, alto)
        if int(mascara.sum()) == 0:
            continue
        lado_obj = inverso.get(int(obj_id), lado) if por_id else lado
        salida.append(
            MascaraCruda(
                mascara=mascara,
                lado=lado_obj,
                origen="sam3_puntos" if por_id else "sam3_texto",
                score=score,
            )
        )
    return salida


def _asignar_por_palma(crudas: list[list[MascaraCruda]], poses: list[FramePose]):
    """El modo texto no trae mano: se queda la máscara que más toca cada palma."""
    salida = []
    for indice, frame in enumerate(poses):
        grupo = crudas[indice] if indice < len(crudas) else []
        asignadas = []
        for lado, mano in frame.manos.items():
            if mano.abierta:
                continue
            mejor = None
            mejor_contacto = 0.0
            for cruda in grupo:
                ys, xs = np.nonzero(cruda.mascara)
                if xs.size == 0:
                    continue
                contacto = float(np.mean(np.hypot(xs - mano.palma[0], ys - mano.palma[1]) <= mano.radio_palma))
                if contacto > mejor_contacto:
                    mejor, mejor_contacto = cruda, contacto
            if mejor is not None and mejor_contacto > 0.0:
                asignadas.append(
                    MascaraCruda(mascara=mejor.mascara, lado=lado, origen="sam3_texto", score=mejor.score)
                )
        salida.append(asignadas)
    return salida


def _reescalar(mascara: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    import cv2

    redimensionada = cv2.resize(mascara.astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST)
    return redimensionada.astype(bool)


def _video_temporal(frames: list[np.ndarray]) -> Path:
    import tempfile

    import cv2

    alto, ancho = frames[0].shape[:2]
    ruta = Path(tempfile.mkstemp(suffix=".mp4")[1])
    writer = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (ancho, alto))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return ruta
