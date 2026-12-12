# Detección zero-shot de lo que hay en la mano

Este proyecto mira un clip corto y responde si hay algo en la mano, sin cajas ni clases de objeto. YOLO-pose solo localiza a la persona y las palmas. SAM 3 segmenta lo que hay delante de la palma. La fiabilidad sale del contacto, del tamaño y de que la máscara se mueva con la mano.

También empaqueta el servicio gRPC **`kanvis-segmentation`** según `KANVIS_SEGMENTATION_SERVICE_SPEC.md`: C2/C3 llaman por gRPC; el servicio lee el chunk desde MinIO (o un layout local) y devuelve `tracking_json` + `roi_fp_review_json`.

Si la pose o SAM 3 fallan, la salida es `fiable: false` / `status=error` y no se inventa un objeto.

## Estructura

```text
ROI_Segmentation-/
  README.md
  requirements.txt                 núcleo y tests
  requirements-gpu.txt             Ultralytics (+ nota SAM 3)
  requirements-service.txt         gRPC, MinIO, métricas
  pyproject.toml
  main.py                          CLI del detector
  pose.py, yolo_pose.py, ancla_npy.py
  prompts.py, segmentador.py
  filtros.py, tracker.py, decision.py, alarma.py
  pipeline.py, cache.py, config.py, tipos.py, memoria.py
  kanvis_segmentation/             servidor gRPC (contrato Kanvis)
  proto/, kanvis/                  proto y stubs
  tools/                           clientes de humo / offline
  scripts/                         build, deploy, smoke
  Dockerfile, docker-compose.segmentation.yml
  fixtures/                        sesión mínima para offline
  tests/                           pruebas sin GPU
  pesos/                           pesos YOLO en runtime (no van en la imagen)
  cache/                           caché local de pose/máscaras
```

## Módulos del detector

| Módulo | Fase | Qué hace |
|---|---|---|
| `cache.py` | 0 | Guarda y recupera pose y máscaras |
| `pose.py`, `yolo_pose.py`, `ancla_npy.py` | 1 | Persona, palmas, ancla C1 |
| `prompts.py`, `segmentador.py` | 2 | Prompt geométrico y SAM 3 |
| `filtros.py` | 3 | Tira piel, antebrazo, ropa y máscaras enormes |
| `tracker.py` | 4 | Sigue el objeto anónimo con la palma |
| `decision.py` | 5 | `sujeta`, `vacia` o `no_fiable` |
| `alarma.py` | 6 | `sostener`, `retirar` o `sin_cambio` |
| `pipeline.py`, `main.py` | 7 | Orquestación y CLI |

`config.py` tiene los umbrales. `tipos.py` tiene los datos entre fases.

### Umbrales contra falsos positivos

| Parámetro | Valor | Efecto |
|---|---|---|
| `conf_muneca_min` | 0.15 | Muñeca YOLO por debajo: no guía a SAM 3 |
| `conf_codo_min` | 0.15 | Igual para el codo |
| `conf_objeto_min` | 0.25 | Máscara candidata solo si la confianza es estrictamente mayor |
| `n_confirm` | 1 | Hits mínimos del tracker |
| `oculto_max_hueco` | 120 | Hueco máximo para `hidden_on_body` |
| `ancla_muneca_max_px` | 140 | Radio del ancla C1 (muñecas 4/5) |

Se cambian con `--config` (YAML plano).

## Entorno local (CLI)

Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Inferencia con GPU:

```bash
pip install -r requirements-gpu.txt
pip install -r requirements-service.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "git+https://github.com/facebookresearch/sam3.git@2345a4ad109ac29c569da749c91d84f10dc08c40"
```

El checkpoint de SAM 3 está restringido en Hugging Face: aceptar la licencia y autenticarse (`hf auth login` o `HF_TOKEN`).

Pesos YOLO-pose: archivo `yolo26n-pose.pt`. Ruta por variable:

```bash
export ZEROSHOT_POSE_WEIGHTS=/ruta/a/yolo26n-pose.pt
```

## Uso del CLI

Fotogramas en `.jpg` / `.jpeg` / `.png`, ordenados por nombre. Sustituye las rutas por las tuyas:

```bash
source .venv/bin/activate
python main.py \
  --frames /ruta/al/clip_frames \
  --salida /ruta/a/la/salida \
  --volcar-cache cache \
  --clip-id mi_clip \
  --dispositivo cuda
```

Vídeo:

```bash
python main.py --video /ruta/al/clip.mp4 --salida /ruta/a/la/salida --dispositivo cuda
```

Cada clip se escribe en una subcarpeta de `--salida` (nombre de la carpeta de frames, del vídeo o de `--clip-id`).

Lote:

```bash
python main.py --carpeta-frames /ruta/a/clips --salida /ruta/a/la/salida --dispositivo cuda --summary
python main.py --videos /ruta/a/clips --salida /ruta/a/la/salida --dispositivo cuda --summary
python main.py --process-all /ruta/a/clips --salida /ruta/a/la/salida --dispositivo cuda --summary --to-report
```

### Ancla multi-persona (`poses_full.npy`)

Con `--ancla-persona_auto_npy` se siembra el sujeto con las muñecas C1 (keypoints **4** y **5**, ≤ `--ancla-distancia`, por defecto **140**). Sin ruta, busca `poses_full.npy` (o `poses_compat.npy` / `poses.npy`) junto a los frames. Si hay `frames_meta.json` con `source_index`, indexa el NPY; si no, remuestrea.

```bash
python main.py \
  --frames /ruta/al/clip_frames \
  --salida /ruta/a/la/salida \
  --ancla-persona_auto_npy \
  --ancla-distancia 140 \
  --dispositivo cuda \
  --summary
```

`--summary` escribe `summary.json` (etiquetas en inglés), con `inference_total_s`, `inference_mean_per_frame_s` e `inference_n_frames`. `--to-report` añade cada clip a `files_processed.txt` al terminar (`nombre;alarm_reason`, append) y un relanzamiento salta los que ya estén en el fichero.

### `--with_risk_action [N]`

Entero opcional (default **4** si se pasa el flag sin valor). `hand_risk_action` solo es `"true"` si durante **N** frames la mano permanece en la **misma zona** (bolsillo, cintura, espalda o bolso) y la posición relativa cuerpo/mano no se mueve (deriva ≤ `risk_action_max_drift`, default 0,06 × altura). Si se mueve o cambia de zona, queda `"false"`. Bolsillo exige muñeca más pegada a la cadera (`dist ≤ 0,10·h`, `|dx| ≤ 0,08·h`).

Con el flag activo se fuerza `hidden_on_body` solo si **a la vez**:

1. `hand_risk_action` es `"true"`
2. hubo objeto en la mano (`had_object` / 1st object HOI-DETR)
3. ese objeto deja de verse después (`present_at_end=false`)
4. el motivo actual **no** es `exits_frame` ni `inside_container`

Sin el flag la alarma del pipeline no se toca (p. ej. 49/61 y 340/435 en `objeto_mano_v1`). El puente HOI-DETR está en `hoi_detr.py` ([repo](https://github.com/AhmadDarKhalil/HOI-DETR), arXiv 2606.17384): acepta el JSON del demo (`hand` / `firstobject` / `hf`) si se aporta; si no, usa `had_object` + `present_at_end` del propio pipeline.

```bash
python main.py \
  --frames /ruta/al/clip_frames \
  --salida /ruta/a/la/salida \
  --dispositivo cuda \
  --summary \
  --with_risk_action
# o: --with_risk_action 5
```

Desde caché (sin GPU):

```bash
python main.py --desde-cache --cache cache --clip-id mi_clip --salida /ruta/a/la/salida
```

## Servicio Docker (`kanvis-segmentation`)

Contrato Kanvis: gRPC **50100**, métricas Prometheus **9109**, imagen `kanvis-segmentation:gpu`. Pesos y token **fuera** de la imagen.

### Variables

| Variable | Uso |
|---|---|
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Checkpoint SAM 3 (Hugging Face) |
| `YOLO_WEIGHTS` | Ruta a `yolo26n-pose.pt` (relativa al cwd o absoluta). Si no se define y existe `./pesos/yolo26n-pose.pt`, se usa esa. Se resuelve a absoluta al montar en `/weights/…` |
| `KANVIS_SEGMENTATION_LISTEN` | Default `0.0.0.0:50100` |
| `KANVIS_SEGMENTATION_METRICS_PORT` | Default `9109` |
| `SEGMENTATION_S3_ENDPOINT_URL` | MinIO (`http://…:9000`) |
| `SEGMENTATION_S3_ACCESS_KEY_ID` / `SEGMENTATION_S3_SECRET_ACCESS_KEY` | Credenciales MinIO |
| `SEGMENTATION_SAM3_WRIST_MATCH_MAX_PX` | Default `140` |
| `SEGMENTATION_RISK_ACTION_N_FRAMES` | Frames quietos en la misma zona (default `4`) |
| `SEGMENTATION_RISK_ACTION_MAX_DRIFT` | Deriva relativa máx. cuerpo/mano (default `0.06`) |
| `SEGMENTATION_WITH_RISK_ACTION` | Si `true`, aplica el forzado HOI+riesgo (default `true`) |
| `SEGMENTATION_HOI_DETR_JSON` | Opcional: JSON exportado por el demo de HOI-DETR para el clip |
| `SEGMENTATION_WORK_DIR` | Scratch (`/tmp/kanvis-segmentation`) |

### Construir y desplegar

Copia los pesos a `pesos/yolo26n-pose.pt` junto al repo (o exporta `YOLO_WEIGHTS` relativa al directorio desde el que lanzas, p. ej. `pesos/yolo26n-pose.pt`).

```bash
export HF_TOKEN=hf_...
# opcional si ya está en ./pesos/yolo26n-pose.pt:
# export YOLO_WEIGHTS=pesos/yolo26n-pose.pt

./scripts/build.sh
./scripts/deploy.sh
```

`deploy.sh` acepta rutas relativas al cwd; solo las convierte a absolutas al montar el volumen. Si el fichero no existe, falla con un mensaje claro.

Equivalente:

```bash
export HF_TOKEN=hf_...
export YOLO_WEIGHTS="$(pwd)/pesos/yolo26n-pose.pt"
docker build --target gpu -t kanvis-segmentation:gpu .
docker compose -f docker-compose.segmentation.yml up -d
```

El contenedor arranca con `python3 -m kanvis_segmentation.server`.

### Humo

```bash
# HealthCheck
TARGET=localhost:50100 FORCE_RPC=1 DRY_RUN=0 ./scripts/smoke_grpc.sh

# ApplySegmentation contra MinIO (DRY_RUN=1 no escribe)
export SOURCE_REF='s3://kanvis-chunks/sessions/{retail}/{store}/{camera}/{session}/'
export POSE_REF="${SOURCE_REF}chunk_001/poses_full.npy"
TARGET=localhost:50100 DRY_RUN=1 ./scripts/smoke_minio.sh

# Offline: layout Kanvis session/chunk_*/frames (+ poses_full.npy)
export SESSION_ROOT=fixtures/session_001
DRY_RUN=0 ./scripts/run_local_offline.sh
# Con la imagen (pesos en ./pesos o YOLO_WEIGHTS relativa):
# USE_DOCKER=1 DRY_RUN=0 ./scripts/run_local_offline.sh
```

`fixtures/session_001` es un layout mínimo de ejemplo para el camino offline.

## Pruebas

Sin GPU:

```bash
pytest
```

## Alarma (CLI)

| `alarma` | Cuándo |
|---|---|
| `sostener` | Objeto fiable oculto junto al cuerpo (`hidden_on_body`) |
| `retirar` | Mano vacía, sigue en mano, separado, o sale de escena |
| `sin_cambio` | Pose/SAM no fiables; no se toca el aviso previo |
