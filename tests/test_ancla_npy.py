"""Ancla por poses_full.npy, sin GPU."""

from __future__ import annotations

import numpy as np
import pytest

from ancla_npy import (
    asignar_ids_persistentes,
    elegir_offset_munecas,
    filtrar_personas_por_poses,
    indices_pose,
    munecas_sesion_px,
    resolver_ruta_poses,
)
from main import construir_parser
from tipos import PersonaCruda


def _persona(
    wx=100.0,
    wy=200.0,
    ox=400.0,
    oy=200.0,
    caja=(50, 40, 450, 420),
) -> PersonaCruda:
    kp = np.zeros((17, 3), dtype=float)
    kp[9] = (wx, wy, 0.95)
    kp[10] = (ox, oy, 0.95)
    kp[0] = (0.5 * (wx + ox), wy - 80, 0.95)
    return PersonaCruda(caja=caja, keypoints=kp, confianza=0.9)


def test_cli_acepta_ancla_persona_auto_npy(tmp_path):
    parser = construir_parser()
    solo = parser.parse_args(
        ["--salida", str(tmp_path), "--frames", "clips", "--ancla-persona_auto_npy"]
    )
    assert solo.ancla_persona_auto_npy is True
    assert solo.ancla_distancia == 140.0
    con_ruta = parser.parse_args(
        [
            "--salida",
            str(tmp_path),
            "--frames",
            "clips",
            "--ancla-persona_auto_npy",
            str(tmp_path / "poses_full.npy"),
            "--ancla-distancia",
            "90",
        ]
    )
    assert con_ruta.ancla_persona_auto_npy == tmp_path / "poses_full.npy"
    assert con_ruta.ancla_distancia == 90.0


def test_resolver_busca_poses_junto_a_frames(tmp_path):
    frames = tmp_path / "clip"
    frames.mkdir()
    npy = frames / "poses_full.npy"
    npy.write_bytes(b"")
    assert resolver_ruta_poses(True, frames_dir=frames) == npy
    # Sin NPY: no aborta; el clip irá sin ancla (una persona).
    assert resolver_ruta_poses(True, frames_dir=tmp_path / "vacia") is None


def test_resolver_sin_npy_devuelve_none_en_lote(tmp_path):
    """--ancla-persona_auto_npy con carpeta sin poses → None, no SystemExit."""
    clip = tmp_path / "a_clip_sin_poses"
    clip.mkdir()
    (clip / "frame_000.jpg").write_bytes(b"x")
    assert resolver_ruta_poses(True, frames_dir=clip) is None
    assert resolver_ruta_poses(tmp_path, frames_dir=clip) is None
    # Archivo concreto inexistente sí aborta.
    with pytest.raises(SystemExit):
        resolver_ruta_poses(tmp_path / "no_existe.npy", frames_dir=clip)


def test_carpeta_frames_con_y_sin_npy_entran_todas(tmp_path):
    """El lote incluye carpetas sin NPY; solo las que lo tienen resuelven ruta."""
    from main import _trabajos

    raiz = tmp_path / "videos"
    rutas_npy = []
    for nombre in ("multi_a", "multi_b"):
        clip = raiz / nombre
        clip.mkdir(parents=True)
        (clip / "frame_000.jpg").write_bytes(b"x")
        npy = clip / "poses_full.npy"
        npy.write_bytes(b"")
        rutas_npy.append(npy)
    sin_npy = raiz / "a_clip_sin_poses"
    sin_npy.mkdir()
    (sin_npy / "frame_000.jpg").write_bytes(b"x")

    parser = construir_parser()
    args = parser.parse_args(
        [
            "--carpeta-frames",
            str(raiz),
            "--salida",
            str(tmp_path / "out"),
            "--ancla-persona_auto_npy",
        ]
    )
    trabajos = _trabajos(args)
    assert [t[0] for t in trabajos] == ["a_clip_sin_poses", "multi_a", "multi_b"]
    resueltas = {
        clip_id: resolver_ruta_poses(args.ancla_persona_auto_npy, frames_dir=frames_dir)
        for clip_id, _, frames_dir, _ in trabajos
    }
    assert resueltas["a_clip_sin_poses"] is None
    assert resueltas["multi_a"] == rutas_npy[0]
    assert resueltas["multi_b"] == rutas_npy[1]

    # Si se pasa el directorio padre como ruta del flag, sigue siendo por clip.
    args_padre = parser.parse_args(
        [
            "--carpeta-frames",
            str(raiz),
            "--salida",
            str(tmp_path / "out"),
            "--ancla-persona_auto_npy",
            str(raiz),
        ]
    )
    assert [
        resolver_ruta_poses(args_padre.ancla_persona_auto_npy, frames_dir=fd)
        for _, _, fd, _ in _trabajos(args_padre)
    ] == [None, *rutas_npy]


def test_procesar_clip_sin_npy_pasa_ancla_none(tmp_path, monkeypatch):
    """Sin poses_full.npy, _procesar_clip no aborta y llama al pipeline sin ancla."""
    from main import _procesar_clip

    frames_dir = tmp_path / "a_clip"
    frames_dir.mkdir()
    (frames_dir / "frame_000.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    visto: dict = {}

    def _fake_cargar(video, frames):
        return [object()], None, ["frame_000.jpg"]

    def _fake_seguro(**kwargs):
        visto.update(kwargs)
        return {"alarma": False, "fiable": True, "manos": {}}

    monkeypatch.setattr("main._cargar", _fake_cargar)
    monkeypatch.setattr("main.procesar_seguro", _fake_seguro)

    resultado = _procesar_clip(
        cfg=object(),
        video=None,
        frames_dir=frames_dir,
        dispositivo="cpu",
        cache_dir=None,
        clip_id="a_clip",
        salida=tmp_path / "out",
        ancla_npy=True,
        ancla_distancia=140.0,
    )
    assert resultado["fiable"] is True
    assert visto.get("ancla_poses_npy") is None
    assert visto.get("ancla_distancia") == 140.0


def test_folder_frames_and_clips_video_y_frames_con_y_sin_npy(tmp_path):
    """--folder_frames_and_clips: vídeo y frames; NPY solo ancla si está en la carpeta de frames."""
    from main import _trabajos

    origen = tmp_path / "mix"
    con_npy = origen / "multi_ok"
    con_npy.mkdir(parents=True)
    (con_npy / "frame_000.jpg").write_bytes(b"x")
    npy = con_npy / "poses_full.npy"
    npy.write_bytes(b"")
    sin_npy = origen / "a_clip"
    sin_npy.mkdir()
    (sin_npy / "frame_000.jpg").write_bytes(b"x")
    (origen / "clip.mp4").write_bytes(b"fake")

    args = construir_parser().parse_args(
        [
            "--folder_frames_and_clips",
            str(origen),
            "--salida",
            str(tmp_path / "out"),
            "--ancla-persona_auto_npy",
        ]
    )
    assert args.ancla_distancia == 140.0
    trabajos = _trabajos(args)
    ids = [t[0] for t in trabajos]
    assert ids == ["a_clip", "clip", "multi_ok"]
    por_id = {cid: (video, frames) for cid, video, frames, _ in trabajos}
    assert por_id["multi_ok"] == (None, con_npy)
    assert por_id["a_clip"] == (None, sin_npy)
    assert por_id["clip"][0] == origen / "clip.mp4"
    assert por_id["clip"][1] is None

    assert resolver_ruta_poses(True, frames_dir=con_npy) == npy
    assert resolver_ruta_poses(True, frames_dir=sin_npy) is None
    assert resolver_ruta_poses(True, frames_dir=None, video=origen / "clip.mp4") is None


def test_video_suelto_con_ancla_auto_no_aborta(tmp_path, monkeypatch):
    from main import _procesar_clip

    video = tmp_path / "toma.mp4"
    video.write_bytes(b"x")
    visto: dict = {}

    monkeypatch.setattr(
        "main._cargar", lambda v, f: ([object()], v, ["frame_000.jpg"])
    )
    monkeypatch.setattr(
        "main.procesar_seguro",
        lambda **kw: visto.update(kw) or {"alarma": False, "fiable": True, "manos": {}},
    )
    resultado = _procesar_clip(
        cfg=object(),
        video=video,
        frames_dir=None,
        dispositivo="cpu",
        cache_dir=None,
        clip_id="toma",
        salida=tmp_path / "out",
        ancla_npy=True,
        ancla_distancia=140.0,
    )
    assert resultado["fiable"] is True
    assert visto["ancla_poses_npy"] is None


def test_frames_sin_jpg_expande_a_subcarpetas(tmp_path):
    from main import _trabajos

    raiz = tmp_path / "videos"
    clip = raiz / "multi_a"
    clip.mkdir(parents=True)
    (clip / "frame_000.jpg").write_bytes(b"x")
    args = construir_parser().parse_args(
        ["--frames", str(raiz), "--salida", str(tmp_path / "out")]
    )
    trabajos = _trabajos(args)
    assert len(trabajos) == 1
    assert trabajos[0][0] == "multi_a"
    assert trabajos[0][2] == clip


def test_indices_pose_uniforme_3fps_sobre_12fps():
    # 24 JPEG a 3 fps ↔ 96 filas a 12 fps → 0,4,8,...,92
    idxs = indices_pose(24, 96)
    assert idxs[0] == 0
    assert idxs[1] == 4
    assert idxs[-1] == 92
    assert idxs == [i * 4 for i in range(24)]
    assert idxs == indices_pose(24, 96, frames_meta=[{"source_index": i * 4} for i in range(24)])


def test_elige_offset_con_mas_munecas_finitas():
    poses = np.full((96, 8, 2), np.nan, dtype=np.float32)
    # Muñecas solo en filas 2,6,10,... (offset 2, stride 4)
    for i in range(24):
        poses[2 + i * 4, 4] = (0.4, 0.5)
    idxs = elegir_offset_munecas(poses, 24)
    assert idxs[0] == 2
    assert idxs[1] == 6
    assert idxs[-1] == 94


def test_munecas_normalizadas_a_pixeles():
    poses = np.full((2, 8, 2), np.nan, dtype=np.float32)
    poses[0, 4] = (0.25, 0.50)
    poses[0, 5] = (0.75, 0.50)
    pts = munecas_sesion_px(poses, 0, 1280, 720)
    assert pts == [(320.0, 360.0), (960.0, 360.0)]


def test_filtra_a_la_persona_cercana_a_c1():
    sujeto = _persona(wx=100, wy=200, ox=180, oy=210, caja=(40, 40, 220, 400))
    otro = _persona(wx=900, wy=200, ox=980, oy=210, caja=(800, 40, 1000, 400))
    poses = np.full((1, 8, 2), np.nan, dtype=np.float32)
    # píxeles ya ( > 1.5 ): muñecas cerca del sujeto
    poses[0, 4] = (105.0, 205.0)
    poses[0, 5] = (175.0, 208.0)
    filtradas, resumen = filtrar_personas_por_poses(
        [[sujeto, otro]], poses, ancho=1280, alto=720, max_px=140.0
    )
    assert resumen["emparejados"] == 1
    assert filtradas == [[sujeto]]


def test_sin_match_con_varias_personas_deja_vacio():
    a = _persona(wx=100, wy=200, caja=(40, 40, 220, 400))
    b = _persona(wx=900, wy=200, caja=(800, 40, 1000, 400))
    poses = np.full((1, 8, 2), np.nan, dtype=np.float32)
    poses[0, 4] = (500.0, 500.0)
    poses[0, 5] = (520.0, 500.0)
    filtradas, resumen = filtrar_personas_por_poses(
        [[a, b]], poses, ancho=1280, alto=720, max_px=40.0
    )
    assert resumen["semilla"] is None
    assert filtradas == [[]]


def test_no_salta_al_transeunte_aunque_c1_lo_prefiera():
    """Semilla en el sujeto; en el frame siguiente C1 encaja con el de detrás."""
    sujeto0 = _persona(wx=760, wy=160, ox=790, oy=150, caja=(738, 55, 810, 268))
    sujeto1 = _persona(wx=752, wy=161, ox=798, oy=153, caja=(736, 56, 807, 269))
    detras = _persona(wx=825, wy=82, ox=858, oy=84, caja=(818, 25, 863, 164))
    poses = np.full((2, 8, 2), np.nan, dtype=np.float32)
    poses[0, 4] = (760.0, 160.0)  # C1 = sujeto al inicio
    poses[1, 4] = (828.0, 81.0)  # C1 = transeúnte
    poses[1, 5] = (855.0, 77.0)
    filtradas, resumen = filtrar_personas_por_poses(
        [[sujeto0], [sujeto1, detras]],
        poses,
        ancho=1280,
        alto=720,
        max_px=140.0,
    )
    assert filtradas[0] == [sujeto0]
    assert filtradas[1] == [sujeto1]
    # El ID anclado se mantiene; C1 del transeúnte no cambia ancla_id.
    assert filtradas[0][0].track_id == filtradas[1][0].track_id == resumen["ancla_id"]
    assert resumen["bloqueados"] == 2


def test_propaga_hacia_atras_si_c1_llega_tarde():
    """multi_009: frames iniciales sin C1; la semilla posterior rellena el frame 0."""
    izq0 = _persona(wx=580, wy=276, ox=590, oy=270, caja=(510, 103, 600, 420))
    der0 = _persona(wx=674, wy=223, ox=672, oy=208, caja=(649, 75, 743, 406))
    izq1 = _persona(wx=588, wy=243, ox=643, oy=231, caja=(568, 86, 654, 352))
    der1 = _persona(wx=643, wy=213, ox=650, oy=210, caja=(631, 61, 702, 343))
    poses = np.full((2, 8, 2), np.nan, dtype=np.float32)
    poses[1, 4] = (648.0, 197.0)  # C1 solo en el segundo frame → derecha
    filtradas, resumen = filtrar_personas_por_poses(
        [[izq0, der0], [izq1, der1]],
        poses,
        ancho=1280,
        alto=720,
        max_px=140.0,
    )
    assert resumen["semilla"] == 1
    assert filtradas[1] == [der1]
    assert filtradas[0] == [der0]


def test_semilla_temprana_no_adopta_al_que_cruza():
    """Singleton temprano gana a un C1 tardío de otra persona (multi_011)."""
    sujeto0 = _persona(wx=700, wy=150, ox=720, oy=148, caja=(680, 55, 760, 250))
    sujeto1 = _persona(wx=702, wy=152, ox=722, oy=150, caja=(682, 57, 754, 248))
    cruce = _persona(wx=140, wy=660, ox=160, oy=650, caja=(60, 600, 200, 720))
    poses = np.full((3, 8, 2), np.nan, dtype=np.float32)
    # C1 solo en el frame del cruce, lejos del sujeto.
    poses[2, 4] = (150.0, 655.0)
    filtradas, resumen = filtrar_personas_por_poses(
        [[sujeto0, cruce], [sujeto1], [sujeto1, cruce]],
        poses,
        ancho=1280,
        alto=720,
        max_px=140.0,
    )
    assert resumen["semilla"] == 1  # singleton temprano, no C1 del cruce
    assert filtradas[0] == [sujeto0]
    assert filtradas[1] == [sujeto1]
    assert filtradas[2] == [sujeto1]


def test_tras_fusion_no_hereda_al_que_cruzo():
    """Cruce genérico: blob fusionado y luego dos personas; se recupera la identidad."""
    sujeto = _persona(wx=650, wy=200, ox=680, oy=195, caja=(620, 60, 710, 340))
    rival = _persona(wx=520, wy=240, ox=560, oy=235, caja=(480, 80, 600, 360))
    fusion = _persona(wx=600, wy=220, ox=640, oy=215, caja=(500, 55, 720, 350))  # más ancha
    sujeto_post = _persona(wx=640, wy=210, ox=670, oy=205, caja=(600, 70, 700, 340))
    rival_post = _persona(wx=500, wy=200, ox=540, oy=195, caja=(450, 60, 580, 330))
    poses = np.full((4, 8, 2), np.nan, dtype=np.float32)
    poses[0, 4] = (655.0, 200.0)
    poses[3, 4] = (645.0, 210.0)

    imagenes = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(4)]
    x1, y1, x2, y2 = sujeto.caja
    imagenes[0][y1:y2, x1:x2] = (40, 40, 200)
    x1, y1, x2, y2 = rival.caja
    imagenes[0][y1:y2, x1:x2] = (200, 40, 40)
    x1, y1, x2, y2 = fusion.caja
    imagenes[1][y1:y2, x1:x2] = (80, 60, 120)
    x1, y1, x2, y2 = sujeto_post.caja
    imagenes[2][y1:y2, x1:x2] = (40, 40, 200)
    x1, y1, x2, y2 = rival_post.caja
    imagenes[2][y1:y2, x1:x2] = (200, 40, 40)
    imagenes[3] = imagenes[2].copy()

    filtradas, resumen = filtrar_personas_por_poses(
        [[sujeto, rival], [fusion], [sujeto_post, rival_post], [sujeto_post, rival_post]],
        poses,
        ancho=1280,
        alto=720,
        max_px=140.0,
        imagenes=imagenes,
    )
    assert filtradas[0] == [sujeto]
    assert filtradas[1] == [fusion]
    assert filtradas[2] == [sujeto_post]
    assert filtradas[3] == [sujeto_post]
    assert resumen["ancla_id"] == filtradas[0][0].track_id == filtradas[3][0].track_id


def test_rival_espacial_obsoleto_no_bloquea_sujeto():
    """Tras merge, la caja rival vieja solapa al sujeto: no debe marcarse rival."""
    sujeto = _persona(wx=650, wy=200, ox=680, oy=195, caja=(630, 60, 700, 340))
    rival = _persona(wx=560, wy=220, ox=590, oy=215, caja=(540, 80, 640, 350))
    fusion = _persona(wx=600, wy=210, ox=630, oy=205, caja=(540, 55, 710, 345))
    # Tras el split, el sujeto cae sobre donde estaba el rival → IoU espacial engaña.
    sujeto_post = _persona(wx=640, wy=205, ox=670, oy=200, caja=(560, 70, 690, 340))
    rival_post = _persona(wx=470, wy=180, ox=500, oy=175, caja=(420, 50, 540, 320))
    poses = np.full((3, 8, 2), np.nan, dtype=np.float32)
    poses[0, 4] = (655.0, 200.0)

    imagenes = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(3)]
    for im, caja, color in (
        (imagenes[0], sujeto.caja, (30, 30, 210)),
        (imagenes[0], rival.caja, (210, 30, 30)),
        (imagenes[1], fusion.caja, (90, 70, 130)),
        (imagenes[2], sujeto_post.caja, (30, 30, 210)),
        (imagenes[2], rival_post.caja, (210, 30, 30)),
    ):
        x1, y1, x2, y2 = caja
        im[y1:y2, x1:x2] = color

    filtradas, resumen = filtrar_personas_por_poses(
        [[sujeto, rival], [fusion], [sujeto_post, rival_post]],
        poses,
        ancho=1280,
        alto=720,
        max_px=140.0,
        imagenes=imagenes,
    )
    assert filtradas[0] == [sujeto]
    assert filtradas[2] == [sujeto_post]
    assert resumen["sin_match"] == 0


def test_ids_persisten_en_merge_y_split():
    """Todas las personas tienen ID; el merge no absorbe un ID en el otro."""
    a = _persona(wx=650, wy=200, ox=680, oy=195, caja=(620, 60, 710, 340))
    b = _persona(wx=520, wy=240, ox=560, oy=235, caja=(480, 80, 600, 360))
    fusion = _persona(wx=600, wy=220, ox=640, oy=215, caja=(500, 55, 720, 350))
    a2 = _persona(wx=640, wy=210, ox=670, oy=205, caja=(600, 70, 700, 340))
    b2 = _persona(wx=500, wy=200, ox=540, oy=195, caja=(450, 60, 580, 330))
    imagenes = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(3)]
    for im, caja, color in (
        (imagenes[0], a.caja, (40, 40, 200)),
        (imagenes[0], b.caja, (200, 40, 40)),
        (imagenes[1], fusion.caja, (80, 60, 120)),
        (imagenes[2], a2.caja, (40, 40, 200)),
        (imagenes[2], b2.caja, (200, 40, 40)),
    ):
        x1, y1, x2, y2 = caja
        im[y1:y2, x1:x2] = color
    ids, merges = asignar_ids_persistentes([[a, b], [fusion], [a2, b2]], imagenes)
    assert ids[0] == [1, 2]
    assert ids[1] == [None] and merges[1] == {1, 2}
    assert set(ids[2]) == {1, 2}
    assert a2.track_id == 1 and b2.track_id == 2
