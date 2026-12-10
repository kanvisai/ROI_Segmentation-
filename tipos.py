"""Tipos que cruzan pose, máscaras, filtros y tracks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PersonaCruda:
    caja: tuple[int, int, int, int]
    keypoints: np.ndarray
    confianza: float = 1.0
    # ID estable entre fotogramas (ancla multi-persona). No se dibuja si no es el anclado.
    track_id: int | None = None


@dataclass
class ManoObs:
    lado: str
    frame: int
    t: float
    muneca: np.ndarray
    codo: np.ndarray | None
    palma: np.ndarray
    radio: float
    radio_palma: float
    direccion: np.ndarray
    puntos_agarre: list[tuple[float, float]]
    confianza: float
    visible: bool
    interpolada: bool
    abierta: bool
    cruce_pose: bool = False


@dataclass
class FramePose:
    frame: int
    t: float
    sujeto: bool
    caja: tuple[int, int, int, int] | None
    torso: tuple[float, float] | None
    altura: float
    caderas: dict[str, np.ndarray]
    manos: dict[str, ManoObs]
    keypoints: np.ndarray | None = None


@dataclass
class MascaraCruda:
    mascara: np.ndarray
    lado: str
    origen: str
    score: float | None = None


@dataclass
class Candidato:
    frame: int
    t: float
    lado: str
    mascara: np.ndarray
    caja: tuple[int, int, int, int]
    centro: np.ndarray
    area: int
    contacto: float
    fraccion_antebrazo: float
    sobresale: bool
    similitud_ropa: float | None
    origen: str
    motivo: str = "aceptada"
    score: float | None = None


@dataclass
class Observacion:
    frame: int
    t: float
    lado: str
    centro: np.ndarray
    palma: np.ndarray
    caja: tuple[int, int, int, int] | None
    contacto: float
    origen: str
    predicho: bool
    score: float | None = None


@dataclass
class Pista:
    id: int
    estado: str
    lado: str
    offset: np.ndarray
    aciertos: int = 0
    fallos: int = 0
    observaciones: list[Observacion] = field(default_factory=list)
    co_movimiento: float | None = None
    motivo_fantasma: str = ""

    @property
    def confirmada(self) -> bool:
        return self.estado == "confirmada"

    def vistas(self) -> list[Observacion]:
        return [obs for obs in self.observaciones if not obs.predicho]
