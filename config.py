"""Parámetros del pipeline. Todos son punto de partida, no verdades medidas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass
class Config:
    # Fase 1
    radio_mano_rel: float = 0.22
    conf_mano: float = 0.25
    # Una muñeca o un codo por debajo no se dibuja ni guía a SAM 3. En
    # fp_clip_02 la muñeca izquierda oculta salía con 0,14-0,47.
    # Muñeca/codo bajos al ocultar el objeto; 0.90 dejaba robos en empty_hand.
    conf_muneca_min: float = 0.15
    conf_codo_min: float = 0.15
    conf_cabeza: float = 0.15
    hueco_interpolacion: int = 2
    ancla_iou_min: float = 0.12
    ancla_muneca_max_px: float = 140.0
    ancla_perdidos_max: int = 12
    permitir_cruce_pose: bool = True

    # Fase 2
    prompt: str = "puntos"  # puntos | texto
    texto_generico: str = "object in the hand"
    umbral_sam: float = 0.5
    version_sam: str = "sam3"
    lado_caja_radios: float = 2.4

    # Fase 3
    # Solo cuenta una máscara con probabilidad de SAM 3 estrictamente mayor.
    conf_objeto_min: float = 0.25
    contacto_min: float = 0.12
    antebrazo_max: float = 0.40
    area_min_discos: float = 0.15
    area_max_discos: float = 8.0
    area_max_persona: float = 0.15
    # 1.0 ≈ desactiva el rechazo por "piel": solo máscaras 100 % dentro de
    # la palma y sin sobresalir. Recupera objetos reales filtrados como piel.
    piel_contacto_min: float = 1.0
    ropa_sim_max: float = 0.80
    cadera_fraccion_altura: float = 0.35
    topk: int = 3
    pixeles_ropa_min: int = 30

    # Fase 4 — 1: detecciones SAM intercaladas en robos cortos
    n_confirm: int = 1
    coast_max: int = 12
    puerta_radios: float = 2.8
    coste_max: float = 0.85
    co_motion_min: float = 0.30
    # Low co-motion is expected when pocketing (object stops with the palm).
    # Keep those tracks if the last real view is still near the torso and short.
    co_motion_bypass_nvis: int = 25
    velocidad_palma_min: float = 4.0
    pares_comov_min: int = 3
    traspaso_radios: float = 1.8

    # Fase 6
    torso_cerca_alturas: float = 0.50
    separado_alturas: float = 0.55
    # Hueco máximo (frames) entre la última vista real del objeto y el último
    # fotograma con sujeto: evita hidden_on_body por tracks muertos hace mucho.
    oculto_max_hueco: int = 120
    # Separators vs FP hidden_on_body: long clips / object near frame edge
    # tend to be walk-offs, not pocket concealments (duration / exits_frame).
    oculto_nframes_max: int = 115
    oculto_edge_min: float = 80.0
    # 999 ≈ desactivado: el tope útil es duración del clip + borde.
    oculto_nvis_max: int = 999
    # HOI (arXiv 2606.17384): el 1.er objeto sigue en la mano (contacto alto,
    # cerca de la palma, por encima del torso) → no es ocultación en cuerpo.
    hoi_sigue_contacto_min: float = 0.55
    hoi_sigue_palma_max: float = 0.40
    hoi_sigue_dy_max: float = -0.05

    # risk_action: misma zona + pose relativa estable durante N frames
    risk_action_n_frames: int = 4
    risk_action_max_drift: float = 0.06

    def hash(self) -> str:
        carga = json.dumps(asdict(self), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(carga.encode("utf-8")).hexdigest()[:16]


def cargar_config(ruta: str | None = None) -> Config:
    if not ruta:
        return Config()
    texto = open(ruta, encoding="utf-8").read()
    datos: dict = {}
    if ruta.endswith(".json"):
        datos = json.loads(texto)
    else:
        datos = _yaml_plano(texto)
    validas = {campo for campo in Config.__dataclass_fields__}
    return Config(**{clave: valor for clave, valor in datos.items() if clave in validas})


def _yaml_plano(texto: str) -> dict:
    """Lee un YAML de un solo nivel. Evita depender de PyYAML."""
    datos: dict = {}
    for linea in texto.splitlines():
        linea = linea.split("#", 1)[0].strip()
        if not linea or ":" not in linea or linea.startswith("-"):
            continue
        clave, valor = linea.split(":", 1)
        clave = clave.strip()
        valor = valor.strip().strip('"').strip("'")
        if valor == "":
            continue
        datos[clave] = _convertir(valor)
    return datos


def _convertir(valor: str):
    bajo = valor.lower()
    if bajo in ("true", "false"):
        return bajo == "true"
    try:
        if "." in valor:
            return float(valor)
        return int(valor)
    except ValueError:
        return valor
