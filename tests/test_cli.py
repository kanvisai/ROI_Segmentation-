"""Parámetros de la línea de comandos, sin GPU."""

from __future__ import annotations

import json

import pytest

from main import carpetas_de_frames, construir_parser, main, resumir, videos_de_carpeta


def test_los_parametros_nuevos_se_aceptan(tmp_path):
    from pathlib import Path

    parser = construir_parser()
    args = parser.parse_args(
        ["--salida", str(tmp_path), "--carpeta-frames", "clips", "--summary"]
    )
    assert args.carpeta_frames == Path("clips")
    assert args.summary is True
    videos = parser.parse_args(["--salida", str(tmp_path), "--videos", "clips"])
    assert videos.videos == Path("clips")


def test_no_mezcla_un_video_con_una_carpeta(tmp_path):
    with pytest.raises(SystemExit):
        construir_parser().parse_args(
            ["--salida", str(tmp_path), "--video", "a.mp4", "--videos", "clips"]
        )


def test_descubre_subcarpetas_con_frames_y_videos(tmp_path):
    con_frames = tmp_path / "clip_a"
    con_frames.mkdir()
    (con_frames / "frame_000.jpg").write_bytes(b"")
    (tmp_path / "vacia").mkdir()
    (tmp_path / "nota.txt").write_text("x")
    (tmp_path / "toma.mp4").write_bytes(b"")
    (tmp_path / "otro.mkv").write_bytes(b"")

    assert [p.name for p in carpetas_de_frames(tmp_path)] == ["clip_a"]
    assert [p.name for p in videos_de_carpeta(tmp_path)] == ["otro.mkv", "toma.mp4"]


def test_carpeta_sin_clips_no_procesa(tmp_path):
    origen = tmp_path / "origen"
    origen.mkdir()
    (origen / "vacia").mkdir()
    codigo = main(
        ["--carpeta-frames", str(origen), "--salida", str(tmp_path / "out"), "--summary"]
    )
    assert codigo == 2
    assert not (tmp_path / "out" / "summary.json").exists()


def test_resumen_quita_el_detalle_por_fotograma():
    completo = {
        "fiable": True,
        "error": None,
        "alarma": "sostener",
        "motivo_alarma": "oculto_en_cuerpo",
        "hubo_objeto": True,
        "sigue_al_final": False,
        "manos": {"derecha": {"estado": "sujeta"}, "izquierda": {"estado": "vacia"}},
        "objetos": [
            {
                "id": 1,
                "lado": "derecha",
                "confianza": 0.6,
                "n_visible": 3,
                "linea": [{"frame": 14}],
            }
        ],
        "por_frame": [{"frame": 0}],
    }
    resumen = resumir(completo, "clip_a")
    assert "por_frame" not in resumen
    assert "linea" not in resumen["objetos"][0]
    assert resumen["clip_id"] == "clip_a"
    assert resumen["manos"]["derecha"]["estado"] == "sujeta"

    from pipeline import a_json

    publicado = json.loads(a_json(completo))
    assert publicado["reliable"] is True
    assert publicado["alarm"] == "sustain"
    assert publicado["alarm_reason"] == "hidden_on_body"
    assert publicado["had_object"] is True
    assert publicado["present_at_end"] is False
    assert publicado["hands"]["right"]["state"] == "holding"
    assert publicado["hands"]["left"]["state"] == "empty"
    assert publicado["objects"][0]["side"] == "right"
    assert publicado["objects"][0]["timeline"][0]["frame"] == 14
    assert "fiable" not in publicado
    assert publicado["per_frame"][0]["frame"] == 0


def test_process_all_junta_videos_y_carpetas_y_escribe_el_informe(tmp_path):
    origen = tmp_path / "origen"
    frames = origen / "clip_a"
    frames.mkdir(parents=True)
    (frames / "frame_000.jpg").write_bytes(b"no-es-jpeg")
    (origen / "toma.mp4").write_bytes(b"no-es-video")
    salida = tmp_path / "out"
    codigo = main(
        [
            "--process-all",
            str(origen),
            "--salida",
            str(salida),
            "--summary",
            "--to-report",
        ]
    )
    assert codigo == 0
    informe = (salida / "files_processed.txt").read_text(encoding="utf-8")
    assert informe == "video_name;alarm_reason\nclip_a;unreliable\ntoma.mp4;unreliable\n"
    resumen = json.loads((salida / "summary.json").read_text(encoding="utf-8"))
    assert resumen["n"] == 2
    assert resumen["clips"][0]["alarm_reason"] == "unreliable"
    assert "motivo_alarma" not in json.dumps(resumen)


def test_folder_frames_and_clips_acepta_el_flag_con_guiones_bajos(tmp_path):
    from pathlib import Path

    args = construir_parser().parse_args(
        ["--salida", str(tmp_path), "--folder_frames_and_clips", "clips"]
    )
    assert args.folder_frames_and_clips == Path("clips")


def test_folder_frames_and_clips_junta_video_y_frames(tmp_path):
    origen = tmp_path / "origen"
    frames = origen / "clip_a"
    frames.mkdir(parents=True)
    (frames / "frame_000.jpg").write_bytes(b"no-es-jpeg")
    (origen / "toma.mp4").write_bytes(b"no-es-video")
    salida = tmp_path / "out"
    codigo = main(
        [
            "--folder_frames_and_clips",
            str(origen),
            "--salida",
            str(salida),
            "--summary",
            "--to-report",
        ]
    )
    assert codigo == 0
    assert (salida / "clip_a" / "agarre.json").is_file()
    assert (salida / "toma" / "agarre.json").is_file()
    informe = (salida / "files_processed.txt").read_text(encoding="utf-8")
    assert "clip_a;unreliable" in informe
    assert "toma.mp4;unreliable" in informe


def test_un_clip_suelto_va_a_su_carpeta(tmp_path):
    frames = tmp_path / "fp_clip_02_frames_chunk_005"
    frames.mkdir()
    (frames / "frame_000.jpg").write_bytes(b"no-es-jpeg")
    salida = tmp_path / "out"
    assert main(["--frames", str(frames), "--salida", str(salida), "--summary"]) == 0
    clip = salida / "fp_clip_02_frames_chunk_005"
    assert (clip / "agarre.json").is_file()
    assert (clip / "summary.json").is_file()
    assert sorted(p.name for p in salida.iterdir()) == ["fp_clip_02_frames_chunk_005"]


def test_cerrar_el_segmentador_no_deja_el_modelo_colgado():
    from memoria import liberar_cuda
    from segmentador import SegmentadorSam3

    segmentador = SegmentadorSam3.__new__(SegmentadorSam3)
    segmentador._predictor = None
    segmentador.cerrar()
    liberar_cuda()
    assert segmentador._predictor is None
