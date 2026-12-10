"""Pruebas del detector zero-shot, sin GPU ni etiquetas de objeto."""

from __future__ import annotations

import numpy as np

from cache import cargar, escribir_manifiesto, volcar
from config import Config
from filtros import filtrar_frame
from pipeline import a_json, procesar
from pose import anclar, preparar
from prompts import prompt_de_mano
from tipos import Candidato, FramePose, ManoObs, MascaraCruda, PersonaCruda
from tracker import seguir


def _kp(altura=400.0, origen=(80, 30), ancho=180.0) -> np.ndarray:
    kp = np.zeros((17, 3), dtype=float)
    x, y = origen
    kp[0] = (x + ancho / 2, y + 30, 0.95)
    kp[5] = (x + 40, y + 80, 0.95)
    kp[6] = (x + ancho - 40, y + 80, 0.95)
    kp[7] = (x + 30, y + 160, 0.95)
    kp[8] = (x + ancho - 30, y + 160, 0.95)
    kp[9] = (x + 20, y + 210, 0.95)
    kp[10] = (x + ancho - 20, y + 210, 0.95)
    kp[11] = (x + 55, y + altura * 0.62, 0.95)
    kp[12] = (x + ancho - 55, y + altura * 0.62, 0.95)
    return kp


def _persona(kp=None, caja=(80, 30, 260, 430), confianza=0.9) -> PersonaCruda:
    return PersonaCruda(caja=caja, keypoints=_kp() if kp is None else kp, confianza=confianza)


def _disco(centro, radio, shape=(480, 360)) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - centro[0]) ** 2 + (yy - centro[1]) ** 2 <= radio**2


def test_ancla_no_salta_a_transeunte():
    sujeto = _persona()
    otro_kp = _kp(origen=(400, 40))
    transeunte = PersonaCruda(caja=(400, 40, 560, 440), keypoints=otro_kp, confianza=0.99)
    frames = [[sujeto], [sujeto], [transeunte], [transeunte]]
    elegidos = anclar(frames, Config())
    assert elegidos[0] is sujeto
    assert elegidos[1] is sujeto
    assert elegidos[2] is None
    assert elegidos[3] is None


def test_mano_abierta_y_palma_delante_de_la_muneca():
    kp = _kp()
    kp[7] = (120, 180, 0.95)
    kp[9] = (120, 340, 0.95)
    kp[11] = (240, 220, 0.95)
    persona = PersonaCruda(caja=(60, 20, 280, 460), keypoints=kp)
    frame = preparar([[persona]], [0.0], Config())[0]
    izquierda = frame.manos["izquierda"]
    assert izquierda.abierta
    assert izquierda.palma[1] > izquierda.muneca[1]


def test_suavizado_marca_hueco_corto():
    personas = []
    tiempos = []
    for i in range(5):
        kp = _kp()
        if i in (2, 3):
            kp[9][2] = 0.0
        personas.append([_persona(kp)])
        tiempos.append(i / 12.0)
    # El hueco solo se rellena si se acepta una muñeca sin confianza propia.
    frames = preparar(personas, tiempos, Config(conf_muneca_min=0.0, conf_codo_min=0.0))
    assert frames[2].manos["izquierda"].interpolada
    assert frames[3].manos["izquierda"].interpolada
    assert not frames[1].manos["izquierda"].interpolada


def test_prompt_no_sale_con_la_mano_abierta_y_separa_puntos():
    kp = _kp()
    frame = preparar([[_persona(kp)]], [0.0], Config())[0]
    mano = frame.manos["izquierda"]
    prompt = prompt_de_mano(mano, frame.torso, Config())
    assert prompt is not None
    assert sum(prompt["point_labels"]) < len(prompt["point_labels"])
    assert prompt["bounding_boxes"][0][2] > 0
    mano.abierta = True
    assert prompt_de_mano(mano, frame.torso, Config()) is None


def test_filtro_piel_antebrazo_y_objeto():
    frame = preparar([[_persona()]], [0.0], Config())[0]
    mano = frame.manos["izquierda"]
    piel = MascaraCruda(_disco(mano.palma, mano.radio_palma * 0.55), "izquierda", "test", 0.95)
    assert filtrar_frame([piel], frame, Config()) == []

    eje = mano.codo * 0.65 + mano.muneca * 0.35
    antebrazo = MascaraCruda(_disco(eje, 14) | _disco(mano.muneca, 10), "izquierda", "test", 0.95)
    assert filtrar_frame([antebrazo], frame, Config()) == []

    centro = mano.palma + mano.direccion * (1.15 * mano.radio_palma)
    objeto = MascaraCruda(_disco(centro, mano.radio_palma * 0.7), "izquierda", "test", 0.95)
    aceptados = filtrar_frame([objeto], frame, Config())
    assert len(aceptados) == 1
    assert aceptados[0].sobresale
    assert aceptados[0].contacto >= 0.12


def test_muneca_o_codo_bajo_90_no_es_mano():
    estricto = Config(conf_muneca_min=0.90, conf_codo_min=0.90)
    kp = _kp()
    kp[9][2] = 0.47
    kp[8][2] = 0.85
    frame = preparar([[_persona(kp)]], [0.0], estricto)[0]
    assert "izquierda" not in frame.manos
    assert "derecha" not in frame.manos

    kp[9][2] = 0.91
    kp[8][2] = 0.91
    frame = preparar([[_persona(kp)]], [0.0], estricto)[0]
    assert set(frame.manos) == {"izquierda", "derecha"}


def test_hueco_interpolado_no_pasa_el_umbral_de_muneca():
    personas = []
    tiempos = []
    for i in range(5):
        kp = _kp()
        if i == 2:
            kp[9][2] = 0.0
        personas.append([_persona(kp)])
        tiempos.append(i / 12.0)
    frames = preparar(personas, tiempos, Config(conf_muneca_min=0.90, conf_codo_min=0.90))
    assert "izquierda" in frames[1].manos
    assert "izquierda" not in frames[2].manos


def test_objeto_solo_con_confianza_mayor_que_90():
    cfg = Config(conf_objeto_min=0.90)
    frame = preparar([[_persona()]], [0.0], cfg)[0]
    mano = frame.manos["izquierda"]
    centro = mano.palma + mano.direccion * (1.15 * mano.radio_palma)
    mascara = _disco(centro, mano.radio_palma * 0.7)
    for score in (None, 0.5, 0.90):
        assert filtrar_frame([MascaraCruda(mascara, "izquierda", "test", score)], frame, cfg) == []
    aceptados = filtrar_frame([MascaraCruda(mascara, "izquierda", "test", 0.93)], frame, cfg)
    assert len(aceptados) == 1
    assert aceptados[0].score == 0.93


def test_score_del_tracker_sustituye_el_1_fijo_de_sam3():
    from segmentador import puntuar_con_tracker

    mascara = np.ones((4, 4), dtype=bool)
    mascaras = [[MascaraCruda(mascara, "derecha", "sam3_puntos", 1.0)] for _ in range(3)]
    puntuar_con_tracker(mascaras, {0: {2: 1.0}, 1: {2: 0.8}, 2: {2: 0.95}}, {"derecha": 0})
    assert mascaras[0][0].score == 0.875
    assert mascaras[1][0].score == 0.8
    assert mascaras[2][0].score == 0.95


def test_filtro_ropa_en_cadera():
    kp = _kp()
    persona = _persona(kp)
    frame = preparar([[persona]], [0.0], Config())[0]
    mano = frame.manos["izquierda"]
    imagen = np.zeros((480, 360, 3), dtype=np.uint8)
    x1, y1, x2, y2 = frame.caja
    imagen[y1:y2, x1:x2] = (20, 20, 180)
    centro = mano.palma + mano.direccion * (0.2 * mano.radio_palma)
    mascara = _disco(centro, mano.radio_palma * 0.9)
    imagen[mascara] = (20, 20, 180)
    cruda = MascaraCruda(mascara, "izquierda", "test", 0.95)
    # Acerca la cadera a la palma para que el fantasma de ropa cumpla las dos condiciones.
    frame.caderas["izquierda"] = np.array(mano.palma)
    assert filtrar_frame([cruda], frame, Config(), imagen) == []
    imagen[mascara] = (180, 220, 40)
    assert len(filtrar_frame([cruda], frame, Config(), imagen)) == 1


def test_histograma_de_gris_no_divide_entre_cero():
    import warnings

    from filtros import _hist_hs

    pixeles = np.array([[10, 10, 10], [0, 0, 0], [200, 10, 10]], dtype=np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        hist = _hist_hs(pixeles)
    assert hist.shape == (64,)
    assert abs(float(hist.sum()) - 1.0) < 1e-6


def test_tracker_sigue_la_palma_y_tira_el_fondo():
    cfg = Config()
    frames = []
    candidatos = []
    for i in range(8):
        palma = np.array([40.0 + i * 14.0, 120.0])
        mano = _mano(i, palma)
        frames.append(_frame(i, {"izquierda": mano}))
        movil = palma + np.array([18.0, 0.0])
        candidatos.append(
            [
                _cand(i, "izquierda", movil, mano.radio_palma),
                _cand(i, "izquierda", np.array([180.0, 40.0]), mano.radio_palma),
            ]
        )
    pistas = seguir(frames, candidatos, cfg)
    assert len(pistas) == 1
    assert pistas[0].co_movimiento is not None
    assert pistas[0].co_movimiento > 0.7


def test_tracker_traspaso_conserva_el_id_y_un_frame_no_nace():
    cfg = Config(n_confirm=2)
    frames = []
    candidatos = []
    for i in range(8):
        izquierda = _mano(i, np.array([80.0, 100.0]), "izquierda")
        derecha = _mano(i, np.array([110.0, 100.0]), "derecha")
        frames.append(_frame(i, {"izquierda": izquierda, "derecha": derecha}))
        if i < 4:
            centro = np.array([96.0, 100.0])
            lado = "izquierda"
        else:
            centro = np.array([126.0, 100.0])
            lado = "derecha"
        candidatos.append([_cand(i, lado, centro, 20.0)])
    pistas = seguir(frames, candidatos, cfg)
    assert len(pistas) == 1
    lados = {obs.lado for obs in pistas[0].vistas()}
    assert lados == {"izquierda", "derecha"}

    una = seguir(frames[:1], candidatos[:1], cfg)
    assert una == []


def test_decision_vacia_sujeta_y_alarma():
    # Objeto lejos del torso: sigue_en_mano, no oculto.
    cfg = Config(torso_cerca_alturas=0.20)
    persona = _persona()
    vacio = procesar([[persona]] * 4, [i / 12 for i in range(4)], [[] for _ in range(4)], cfg)
    assert vacio["alarma"] == "retirar"
    assert vacio["motivo_alarma"] == "mano_vacia"
    assert vacio["manos"]["izquierda"]["estado"] == "vacia"

    base = preparar([[persona]], [0.0], cfg)[0]
    mano = base.manos["izquierda"]
    personas = []
    mascaras = []
    tiempos = []
    for i in range(6):
        kp = _kp()
        kp[9][0] = mano.muneca[0] + i * 8.0
        personas.append([_persona(kp)])
        tiempos.append(i / 12)
        poses = preparar(personas, tiempos, cfg)
        palma = poses[-1].manos["izquierda"].palma
        direccion = poses[-1].manos["izquierda"].direccion
        radio = poses[-1].manos["izquierda"].radio_palma
        centro = palma + direccion * (1.15 * radio)
        mascaras.append([MascaraCruda(_disco(centro, radio * 0.7), "izquierda", "test", 0.95)])
    sujeto = procesar(personas, tiempos, mascaras, cfg)
    assert sujeto["hubo_objeto"]
    assert sujeto["manos"]["izquierda"]["estado"] == "sujeta"
    assert sujeto["alarma"] == "retirar"
    assert sujeto["motivo_alarma"] == "sigue_en_mano"
    assert a_json(sujeto) == a_json(procesar(personas, tiempos, mascaras, cfg))


def test_alarma_sostiene_si_el_objeto_acaba_en_el_cuerpo():
    cfg = Config(coast_max=2)
    persona = _persona()
    personas = []
    mascaras = []
    tiempos = []
    for i in range(4):
        personas.append([persona])
        tiempos.append(i / 12)
        frame = preparar(personas, tiempos, cfg)[-1]
        mano = frame.manos["izquierda"]
        centro = np.array(frame.torso) + np.array([8.0, 6.0])
        # El centro cae junto al torso y la máscara sigue tocando la palma.
        radio = mano.radio_palma
        mascara = _disco(mano.palma, radio * 0.5) | _disco(centro, radio * 0.45)
        mascaras.append([MascaraCruda(mascara, "izquierda", "test", 0.95)])
    for i in range(4, 8):
        personas.append([persona])
        tiempos.append(i / 12)
        mascaras.append([])
    resultado = procesar(personas, tiempos, mascaras, cfg)
    assert resultado["hubo_objeto"]
    assert resultado["sigue_al_final"] is False
    assert resultado["alarma"] == "sostener"
    assert resultado["motivo_alarma"] == "oculto_en_cuerpo"


def test_alarma_retira_si_sale_de_escena_con_objeto():
    """Persona desaparece del frame con el objeto aún en la mano ≠ hidden_on_body."""
    # torso_cerca más estricto: el objeto en la palma no cuenta como oculto en torso.
    cfg = Config(coast_max=2, torso_cerca_alturas=0.25)
    persona = _persona()
    personas = []
    mascaras = []
    tiempos = []
    for i in range(5):
        personas.append([persona])
        tiempos.append(i / 12)
        frame = preparar(personas, tiempos, cfg)[-1]
        mano = frame.manos["izquierda"]
        centro = mano.palma + mano.direccion * (1.1 * mano.radio_palma)
        mascaras.append(
            [MascaraCruda(_disco(centro, mano.radio_palma * 0.7), "izquierda", "test", 0.95)]
        )
    for i in range(5, 9):
        personas.append([])  # sale de escena
        tiempos.append(i / 12)
        mascaras.append([])
    resultado = procesar(personas, tiempos, mascaras, cfg)
    assert resultado["hubo_objeto"]
    assert resultado["alarma"] == "retirar"
    assert resultado["motivo_alarma"] == "sale_de_escena"


def test_alarma_oculto_aunque_el_sujeto_salga_despues():
    """Objeto junto al torso y palmas vacías; luego la persona sale → sigue siendo robo."""
    cfg = Config(coast_max=2, oculto_max_hueco=8)
    persona = _persona()
    personas = []
    mascaras = []
    tiempos = []
    for i in range(4):
        personas.append([persona])
        tiempos.append(i / 12)
        frame = preparar(personas, tiempos, cfg)[-1]
        mano = frame.manos["izquierda"]
        centro = np.array(frame.torso) + np.array([8.0, 6.0])
        radio = mano.radio_palma
        mascara = _disco(mano.palma, radio * 0.5) | _disco(centro, radio * 0.45)
        mascaras.append([MascaraCruda(mascara, "izquierda", "test", 0.95)])
    for i in range(4, 6):
        personas.append([persona])
        tiempos.append(i / 12)
        mascaras.append([])
    for i in range(6, 9):
        personas.append([])
        tiempos.append(i / 12)
        mascaras.append([])
    resultado = procesar(personas, tiempos, mascaras, cfg)
    assert resultado["hubo_objeto"]
    assert resultado["alarma"] == "sostener"
    assert resultado["motivo_alarma"] == "oculto_en_cuerpo"


def test_alarma_no_oculto_si_la_vista_es_muy_antigua():
    """Track muerto lejos del último sujeto no debe disparar hidden_on_body."""
    cfg = Config(coast_max=2, oculto_max_hueco=3, n_confirm=2)
    persona = _persona()
    personas = []
    mascaras = []
    tiempos = []
    for i in range(3):
        personas.append([persona])
        tiempos.append(i / 12)
        frame = preparar(personas, tiempos, cfg)[-1]
        mano = frame.manos["izquierda"]
        centro = np.array(frame.torso) + np.array([8.0, 6.0])
        radio = mano.radio_palma
        mascara = _disco(mano.palma, radio * 0.5) | _disco(centro, radio * 0.45)
        mascaras.append([MascaraCruda(mascara, "izquierda", "test", 0.95)])
    # Muchos frames con sujeto y sin objeto: la vista queda antigua.
    for i in range(3, 12):
        personas.append([persona])
        tiempos.append(i / 12)
        mascaras.append([])
    resultado = procesar(personas, tiempos, mascaras, cfg)
    assert resultado["hubo_objeto"]
    assert resultado["motivo_alarma"] != "oculto_en_cuerpo"


def test_tracker_confirma_con_detecciones_dispersas():
    """Huecos entre detecciones: la tentativa costa y acumula n_confirm."""
    cfg = Config(coast_max=5, n_confirm=2)
    persona = _persona()
    personas = []
    mascaras = []
    tiempos = []
    for i in range(8):
        personas.append([persona])
        tiempos.append(i / 12)
        frame = preparar(personas, tiempos, cfg)[-1]
        mano = frame.manos["izquierda"]
        if i in (0, 4):
            centro = mano.palma + mano.direccion * (1.1 * mano.radio_palma)
            mascaras.append(
                [MascaraCruda(_disco(centro, mano.radio_palma * 0.7), "izquierda", "test", 0.95)]
            )
        else:
            mascaras.append([])
    resultado = procesar(personas, tiempos, mascaras, cfg)
    assert resultado["hubo_objeto"]
    assert any(o.get("n_visible", 0) >= 2 for o in resultado.get("objetos") or [])


def test_filtro_rechaza_mascara_de_pantalon():
    kp = _kp()
    persona = _persona(kp)
    frame = preparar([[persona]], [0.0], Config())[0]
    mano = frame.manos["izquierda"]
    imagen = np.zeros((480, 360, 3), dtype=np.uint8)
    x1, y1, x2, y2 = frame.caja
    imagen[y1:y2, x1:x2] = (40, 40, 160)
    # Máscara grande bajo la cadera (pantalón), tocando un poco la palma.
    cy = y1 + int(0.72 * (y2 - y1))
    cx = int(0.5 * (x1 + x2))
    mascara = _disco((cx, cy), mano.radio_palma * 2.2, shape=(480, 360))
    mascara |= _disco(mano.palma, mano.radio_palma * 0.4, shape=(480, 360))
    imagen[mascara] = (40, 40, 160)
    frame.caderas["izquierda"] = np.array([cx, cy], dtype=float)
    cruda = MascaraCruda(mascara, "izquierda", "test", 0.99)
    assert filtrar_frame([cruda], frame, Config(), imagen) == []


def test_cache_redonda_y_manifiesto(tmp_path):
    persona = _persona()
    mascara = np.zeros((40, 30), dtype=bool)
    mascara[5:15, 8:18] = True
    cruda = MascaraCruda(mascara, "izquierda", "test", 0.95)
    volcar(tmp_path, "c1", [0.0], [[persona]], [[cruda]], "abc", True)
    personas, mascaras, tiempos, ok, huella = cargar(tmp_path, "c1")
    assert ok and huella == "abc" and tiempos == [0.0]
    assert personas[0][0].caja == persona.caja
    assert np.array_equal(mascaras[0][0].mascara, mascara)
    assert mascaras[0][0].score == 0.95
    escribir_manifiesto(tmp_path / "manifest.yaml", [{"path": "clips/a", "session_id": "s", "split": "test"}])
    texto = (tmp_path / "manifest.yaml").read_text(encoding="utf-8")
    assert "split: test" in texto


def test_sam_ausente_no_fabrica_objeto():
    resultado = procesar([[_persona()]] * 3, [0.0, 0.1, 0.2], None, Config())
    assert resultado["fiable"] is False
    assert resultado["alarma"] == "sin_cambio"
    assert resultado["hubo_objeto"] is False
    assert resultado["objetos"] == []


def _mano(frame: int, palma: np.ndarray, lado: str = "izquierda") -> ManoObs:
    direccion = np.array([1.0, 0.0])
    return ManoObs(
        lado=lado,
        frame=frame,
        t=frame / 12.0,
        muneca=palma - np.array([12.0, 0.0]),
        codo=palma - np.array([40.0, 0.0]),
        palma=palma,
        radio=50.0,
        radio_palma=20.0,
        direccion=direccion,
        puntos_agarre=[tuple(palma)],
        confianza=0.9,
        visible=True,
        interpolada=False,
        abierta=False,
    )


def _frame(i: int, manos: dict) -> FramePose:
    return FramePose(
        frame=i,
        t=i / 12.0,
        sujeto=True,
        caja=(20, 20, 220, 420),
        torso=(120.0, 200.0),
        altura=400.0,
        caderas={},
        manos=manos,
    )


def test_guarda_un_jpeg_por_fotograma(tmp_path):
    from dibujo import guardar_fotogramas

    imagen = np.zeros((30, 40, 3), dtype=np.uint8)
    destino = guardar_fotogramas(tmp_path, [imagen, imagen], nombres=["frame_000.jpg", "frame_001.jpg"])
    assert (destino / "frame_000.jpg").is_file()
    assert (destino / "frame_001.jpg").is_file()


def _cand(frame: int, lado: str, centro: np.ndarray, radio: float) -> Candidato:
    mascara = _disco(centro, 8, shape=(240, 320))
    return Candidato(
        frame=frame,
        t=frame / 12.0,
        lado=lado,
        mascara=mascara,
        caja=(int(centro[0] - 8), int(centro[1] - 8), int(centro[0] + 8), int(centro[1] + 8)),
        centro=np.array(centro, dtype=float),
        area=int(mascara.sum()),
        contacto=0.6,
        fraccion_antebrazo=0.0,
        sobresale=True,
        similitud_ropa=None,
        origen="test",
    )
