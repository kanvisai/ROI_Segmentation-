"""Línea de comandos del detector zero-shot.

No sustituye al servicio legado. Si SAM 3 o la pose fallan, escribe un JSON
con fiable=false y no da el clip por bueno.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Antes de que PyTorch reserve la GPU. Evita que el caché quede fragmentado
# entre un vídeo y el siguiente.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from ancla_npy import resolver_ruta_poses
from cache import escribir_manifiesto
from config import cargar_config
from memoria import liberar_cuda
from pipeline import a_json, desde_cache, procesar_seguro

IMAGENES = {".jpg", ".jpeg", ".png"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detecta lo que hay en la mano, sin clases.")
    origen = parser.add_mutually_exclusive_group()
    origen.add_argument("--video", type=Path, help="Un vídeo")
    origen.add_argument("--frames", type=Path, help="Una carpeta de fotogramas jpg/png")
    origen.add_argument(
        "--carpeta-frames",
        type=Path,
        help="Procesa cada subcarpeta que contenga fotogramas",
    )
    origen.add_argument(
        "--videos",
        type=Path,
        help="Procesa cada vídeo de la carpeta",
    )
    origen.add_argument(
        "--process-all",
        type=Path,
        help="Procesa los vídeos y las subcarpetas de fotogramas de ese directorio",
    )
    origen.add_argument(
        "--folder_frames_and_clips",
        type=Path,
        help=(
            "Igual que --videos + --carpeta-frames: vídeos sueltos y subcarpetas "
            "de fotogramas de esa carpeta"
        ),
    )
    origen.add_argument("--desde-cache", action="store_true")
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache", type=Path, help="Directorio de caché para --desde-cache")
    parser.add_argument("--clip-id", default="clip")
    parser.add_argument(
        "--volcar-cache",
        nargs="?",
        const=True,
        default=None,
        type=Path,
        help="Guarda la caché. Sin ruta usa --cache o la carpeta cache",
    )
    parser.add_argument("--dispositivo", default="cpu")
    parser.add_argument(
        "--ancla-persona_auto_npy",
        nargs="?",
        const=True,
        default=None,
        type=Path,
        help=(
            "Ancla al sujeto de la sesión con las muñecas 4/5 de poses_full.npy "
            "(C1). Sin ruta busca poses_full.npy junto a los frames; "
            "si no hay NPY, procesa como una persona sin ancla"
        ),
    )
    parser.add_argument(
        "--ancla-distancia",
        type=float,
        default=140.0,
        help="Distancia máxima en píxeles entre muñecas YOLO y poses_full (default 140)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Escribe summary.json con la decisión, sin el detalle por fotograma",
    )
    parser.add_argument(
        "--to-report",
        action="store_true",
        help="Escribe files_processed.txt con el nombre y el motivo de la alarma",
    )
    parser.add_argument("--manifiesto", type=Path, help="Escribe un manifiesto vacío de ejemplo y sale")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)

    if args.manifiesto:
        escribir_manifiesto(
            args.manifiesto,
            [{"path": "clips/ejemplo", "session_id": "sesion", "split": "dev"}],
        )
        return 0

    cfg = cargar_config(str(args.config) if args.config else None)
    args.salida.mkdir(parents=True, exist_ok=True)
    cache_dir = _directorio_cache(args)
    trabajos = _trabajos(args)
    if trabajos is None:
        if cache_dir is None:
            print("Hace falta --cache o --volcar-cache CARPETA junto a --desde-cache", file=sys.stderr)
            return 2
        resultado = desde_cache(cache_dir, args.clip_id, cfg)
        salida = args.salida / args.clip_id
        salida.mkdir(parents=True, exist_ok=True)
        resumen = _guardar_clip(salida, args.clip_id, resultado, args.summary, imprimir_ruta=True)
        if args.to_report:
            escribir_informe(args.salida / "files_processed.txt", [(args.clip_id, resumen.get("motivo_alarma"))])
        return 0

    if not trabajos:
        print("No hay clips que procesar en la carpeta indicada", file=sys.stderr)
        return 2

    resumenes = []
    informe = []
    varios = (
        len(trabajos) > 1
        or args.carpeta_frames
        or args.videos
        or args.process_all
        or args.folder_frames_and_clips
    )
    if varios:
        print(f"Procesando {len(trabajos)} clips" + (
            " con --ancla-persona_auto_npy (con NPY ancla; sin NPY una persona)"
            if args.ancla_persona_auto_npy
            else ""
        ))
    for clip_id, video, frames_dir, nombre in trabajos:
        salida = args.salida / clip_id
        salida.mkdir(parents=True, exist_ok=True)
        try:
            resultado = _procesar_clip(
                cfg,
                video,
                frames_dir,
                args.dispositivo,
                cache_dir,
                clip_id,
                salida,
                ancla_npy=args.ancla_persona_auto_npy,
                ancla_distancia=args.ancla_distancia,
            )
        finally:
            liberar_cuda()
        resumen = _guardar_clip(salida, clip_id, resultado, args.summary, imprimir_ruta=not varios)
        resumenes.append(resumen)
        informe.append((nombre, resumen.get("motivo_alarma")))
    if args.summary and varios:
        _escribir_resumen(args.salida / "summary.json", resumenes)
        fiables = sum(1 for item in resumenes if item["fiable"])
        print(f"{args.salida / 'summary.json'}  clips={len(resumenes)}  fiables={fiables}")
    if args.to_report:
        escribir_informe(args.salida / "files_processed.txt", informe)
    return 0


def carpetas_de_frames(directorio: Path) -> list[Path]:
    """Subcarpetas inmediatas que contienen al menos un fotograma."""
    if not directorio.is_dir():
        raise SystemExit(f"No existe la carpeta {directorio}")
    return [
        ruta
        for ruta in sorted(p for p in directorio.iterdir() if p.is_dir() and not p.name.startswith("."))
        if _tiene_fotogramas(ruta)
    ]


def videos_de_carpeta(directorio: Path) -> list[Path]:
    """Vídeos sueltos en la carpeta, sin entrar en subcarpetas."""
    if not directorio.is_dir():
        raise SystemExit(f"No existe la carpeta {directorio}")
    return sorted(
        ruta
        for ruta in directorio.iterdir()
        if ruta.is_file() and ruta.suffix.lower() in VIDEOS and not ruta.name.startswith(".")
    )


def entradas_process_all(directorio: Path) -> list[tuple[str, Path | None, Path | None, str]]:
    """Vídeos y subcarpetas de fotogramas. El nombre del informe conserva la extensión."""
    entradas = [(ruta.name, None, ruta, ruta.name) for ruta in carpetas_de_frames(directorio)]
    ocupados = {item[0] for item in entradas}
    for ruta in videos_de_carpeta(directorio):
        clip_id = ruta.stem if ruta.stem not in ocupados else ruta.name
        entradas.append((clip_id, ruta, None, ruta.name))
    entradas.sort(key=lambda item: item[3])
    return entradas


def escribir_informe(ruta: Path, filas: list[tuple[str, str | None]]) -> None:
    """video_name;alarm_reason, con el motivo ya traducido al inglés."""
    from pipeline import traducir

    lineas = ["video_name;alarm_reason"]
    for nombre, motivo in filas:
        motivo_en = "" if motivo is None else traducir(motivo, "motivo_alarma")
        lineas.append(f"{nombre};{motivo_en}")
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


def resumir(resultado: dict, clip_id: str) -> dict:
    """Decisión del clip, sin por_frame ni la trayectoria de cada objeto."""
    objetos = []
    for objeto in resultado.get("objetos") or []:
        objetos.append(
            {
                "id": objeto.get("id"),
                "lado": objeto.get("lado"),
                "confianza": objeto.get("confianza"),
                "confianza_deteccion": objeto.get("confianza_deteccion"),
                "n_visible": objeto.get("n_visible"),
            }
        )
    return {
        "clip_id": clip_id,
        "fiable": resultado.get("fiable"),
        "error": resultado.get("error"),
        "alarma": resultado.get("alarma"),
        "motivo_alarma": resultado.get("motivo_alarma"),
        "hubo_objeto": resultado.get("hubo_objeto"),
        "sigue_al_final": resultado.get("sigue_al_final"),
        "manos": resultado.get("manos"),
        "objetos": objetos,
    }


def _trabajos(args) -> list[tuple[str, Path | None, Path | None, str]] | None:
    if args.desde_cache:
        return None
    if args.process_all is not None:
        return entradas_process_all(args.process_all)
    if args.folder_frames_and_clips is not None:
        return entradas_process_all(args.folder_frames_and_clips)
    if args.carpeta_frames is not None:
        return [(ruta.name, None, ruta, ruta.name) for ruta in carpetas_de_frames(args.carpeta_frames)]
    if args.videos is not None:
        return [(ruta.stem, ruta, None, ruta.name) for ruta in videos_de_carpeta(args.videos)]
    if args.frames is not None or args.video is not None:
        # `--frames DIR` sin jpg/png sueltos pero con subcarpetas → mismo lote
        # que `--carpeta-frames` (p. ej. videos/ con multi*).
        if args.frames is not None and args.frames.is_dir() and not _tiene_fotogramas(args.frames):
            sub = carpetas_de_frames(args.frames)
            if sub:
                print(
                    f"--frames {args.frames} no tiene fotogramas sueltos; "
                    f"se procesan {len(sub)} subcarpetas (como --carpeta-frames)"
                )
                return [(ruta.name, None, ruta, ruta.name) for ruta in sub]
        clip_id = args.clip_id
        nombre = args.clip_id
        if args.frames is not None:
            nombre = args.frames.name
            if clip_id == "clip":
                clip_id = nombre
        elif args.video is not None:
            nombre = args.video.name
            if clip_id == "clip":
                clip_id = args.video.stem
        return [(clip_id, args.video, args.frames, nombre)]
    raise SystemExit(
        "Indica --video, --frames, --carpeta-frames, --videos, --process-all, "
        "--folder_frames_and_clips o --desde-cache"
    )


def _procesar_clip(
    cfg,
    video,
    frames_dir,
    dispositivo,
    cache_dir,
    clip_id,
    salida,
    ancla_npy=None,
    ancla_distancia: float = 140.0,
    segmentador=None,
    liberar_al_final: bool = True,
) -> dict:
    from pipeline import _fallo

    try:
        frames, video_leido, nombres = _cargar(video, frames_dir)
        ruta_poses = resolver_ruta_poses(ancla_npy, frames_dir=frames_dir, video=video)
        if ancla_npy and ruta_poses is None:
            print(f"{clip_id}: sin poses_full.npy → una persona (sin ancla)")
        return procesar_seguro(
            frames=frames,
            cfg=cfg,
            video=video_leido,
            dispositivo=dispositivo,
            cache_dir=cache_dir,
            clip_id=clip_id,
            salida=salida,
            nombres=nombres,
            ancla_poses_npy=ruta_poses,
            ancla_distancia=ancla_distancia,
            segmentador=segmentador,
            liberar_al_final=liberar_al_final,
        )
    except SystemExit as exc:
        mensaje = exc.code if isinstance(exc.code, str) else "no se pudo leer el clip"
        return _fallo(cfg, mensaje)
    except Exception as exc:
        return _fallo(cfg, str(exc))


def _guardar_clip(salida: Path, clip_id: str, resultado: dict, summary: bool, imprimir_ruta: bool) -> dict:
    ruta = salida / "agarre.json"
    ruta.write_text(a_json(resultado), encoding="utf-8")
    resumen = resumir(resultado, clip_id)
    if summary:
        (salida / "summary.json").write_text(a_json(resumen), encoding="utf-8")
    derecha = (resumen.get("manos") or {}).get("derecha") or {}
    izquierda = (resumen.get("manos") or {}).get("izquierda") or {}
    linea = (
        f"{clip_id}  alarma={resultado['alarma']}  fiable={resultado['fiable']}  "
        f"derecha={derecha.get('estado')}  izquierda={izquierda.get('estado')}"
    )
    print(f"{ruta}  {linea}" if imprimir_ruta else linea)
    return resumen


def _escribir_resumen(ruta: Path, resumenes: list[dict]) -> None:
    if len(resumenes) == 1:
        cuerpo = resumenes[0]
    else:
        cuerpo = {
            "n": len(resumenes),
            "n_fiables": sum(1 for item in resumenes if item.get("fiable")),
            "clips": resumenes,
        }
    ruta.write_text(a_json(cuerpo), encoding="utf-8")


def _directorio_cache(args) -> Path | None:
    if args.volcar_cache is None and not args.desde_cache:
        return None
    if args.volcar_cache is True or args.volcar_cache is None:
        return args.cache or Path("cache")
    return args.volcar_cache


def _tiene_fotogramas(carpeta: Path) -> bool:
    return any(ruta.is_file() and ruta.suffix.lower() in IMAGENES for ruta in carpeta.iterdir())


def _cargar(video: Path | None, frames_dir: Path | None):
    import cv2

    if frames_dir is not None:
        rutas = sorted(
            p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGENES
        )
        frames = [cv2.imread(str(ruta)) for ruta in rutas]
        validos = [(ruta.name, imagen) for ruta, imagen in zip(rutas, frames) if imagen is not None]
        if not validos:
            raise SystemExit(f"No hay fotogramas legibles en {frames_dir}")
        nombres, imagenes = zip(*validos)
        return list(imagenes), None, list(nombres)
    if video is None:
        raise SystemExit(
            "Indica --video, --frames, --carpeta-frames, --videos, --process-all, "
            "--folder_frames_and_clips o --desde-cache"
        )
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"No se pudo leer {video}")
    return frames, video, [f"frame_{i:03d}.jpg" for i in range(len(frames))]


if __name__ == "__main__":
    raise SystemExit(main())
