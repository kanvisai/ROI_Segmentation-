"""Suelta la memoria de la GPU al terminar cada clip.

SAM 3 y YOLO se quedan reservando bloques aunque el clip ya haya acabado.
El siguiente vídeo entonces no puede reservar ni unos megas y hereda un fallo.
"""

from __future__ import annotations


def liberar_cuda() -> None:
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    torch.cuda.empty_cache()
    ipc = getattr(torch.cuda, "ipc_collect", None)
    if ipc is not None:
        try:
            ipc()
        except Exception:
            pass
