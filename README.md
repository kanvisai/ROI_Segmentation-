# Detección zero-shot de lo que hay en la mano

Este proyecto mira un clip corto y responde si hay algo en la mano, sin cajas ni clases de objeto. YOLO-pose solo localiza a la persona y las palmas. SAM 3 segmenta lo que hay delante de la palma. La fiabilidad sale del contacto, del tamaño y de que la máscara se mueva con la mano.

No sustituye al servicio legado de `old_version/`. Si la pose o SAM 3 fallan, la salida es `fiable: false` y no se inventa un objeto.

El diseño por fases está en `Implementation_phases.MD`. El plan anterior, más amplio, está en `KANVIS_MOT_IMPLEMENTATION_PLAN.md`.

## Estructura

```text
ROI_Segmentation-/
  README.md                 este documento
  requirements.txt          núcleo y tests
  requirements-gpu.txt      YOLO y la nota de instalación de SAM 3
  pyproject.toml
  main.py                   línea de comandos
  pose.py, yolo_pose.py     fase 1, persona y manos
  prompts.py, segmentador.py
                            fase 2, SAM 3
  filtros.py                fase 3
  tracker.py                fase 4
  decision.py               fase 5
  alarma.py                 fase 6
  pipeline.py               fases 0 a 7 juntas
  cache.py, config.py, tipos.py
  tests/                    pruebas sin GPU
  videos/                   clips de trabajo (no se suben a git)
  salidas/                  agarre.json de cada ejecución
  cache/                    pose y máscaras para repetir sin GPU
  .venv/                    entorno del proyecto
  old_version/              servicio anterior y pesos locales
```

`videos/`, `salidas/`, `cache/`, `.venv/` y `old_version/` no forman parte del código.

## Módulos

| Módulo | Fase | Qué hace |
|---|---|---|
| `cache.py` | 0 | Guarda y recupera pose y máscaras |
| `pose.py`, `yolo_pose.py` | 1 | Una persona, palmas, mano abierta, huecos cortos |
| `prompts.py`, `segmentador.py` | 2 | Prompt geométrico y SAM 3 |
| `filtros.py` | 3 | Tira piel, antebrazo, ropa y máscaras enormes |
| `tracker.py` | 4 | Sigue el objeto anónimo con la palma |
| `decision.py` | 5 | `sujeta`, `vacia` o `no_fiable` |
| `alarma.py` | 6 | `sostener`, `retirar` o `sin_cambio`, sin nombrar el objeto |
| `pipeline.py`, `main.py` | 7 | Orquestación y línea de comandos |

`config.py` tiene los umbrales. `tipos.py` tiene los datos que pasan de una fase a la siguiente.

### Umbrales contra falsos positivos

| Parámetro | Valor | Efecto |
|---|---|---|
| `conf_muneca_min` | 0.15 | Una muñeca de YOLO-pose por debajo no se dibuja, no guía a SAM 3 y no cuenta como mano. Se mira la confianza cruda, antes de suavizar o interpolar |
| `conf_codo_min` | 0.15 | Igual para el codo del mismo brazo. Sin codo fiable, la dirección de la palma es una conjetura |
| `conf_objeto_min` | 0.25 | Una máscara solo es candidata si su confianza de detección es estrictamente mayor |
| `n_confirm` | 1 | Hits mínimos del tracker para confirmar un objeto |
| `oculto_max_hueco` | 120 | Frames máximos entre la última vista real del objeto y el último frame con sujeto para `hidden_on_body` |

La confianza de detección es la probabilidad de presencia que el tracker de SAM 3 da en cada fotograma, con la sigmoide aplicada. Con prompts de puntos, `out_probs` vale siempre 1,0, así que no sirve. En el fotograma del prompt el tracker también vale 1,0 por construcción, y ahí se usa la mediana del resto de fotogramas de ese objeto. Sale en `objects[].detection_confidence` y en cada punto de `timeline`.

Los tres valores se cambian con `--config`, en un YAML plano:

```yaml
conf_muneca_min: 0.15
conf_codo_min: 0.15
conf_objeto_min: 0.25
```

Con `0.0` en los tres se vuelve al comportamiento más permisivo. Una caché antigua no guarda la confianza de la máscara, de modo que `--desde-cache` sobre ella no da objetos salvo con `conf_objeto_min: 0.0`.

## Entorno

Hace falta Python 3.12. Desde la raíz del repositorio:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Para procesar imágenes de verdad también hacen falta los pesos de pose, Ultralytics y SAM 3:

```bash
pip install -r requirements-gpu.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "git+https://github.com/facebookresearch/sam3.git@2345a4ad109ac29c569da749c91d84f10dc08c40"
```

El checkpoint de SAM 3 está restringido en Hugging Face. Hay que aceptar la licencia del modelo e iniciar sesión con `hf auth login`.

Los pesos de YOLO-pose que ya usa este equipo están en `old_version/pesos/yolo26n-pose.pt`. Otra ruta se indica con `ZEROSHOT_POSE_WEIGHTS`.

## Uso

Los fotogramas van sueltos en la carpeta, en `.jpg`, `.jpeg` o `.png`, y se leen por orden de nombre.

```bash
source .venv/bin/activate
python main.py \
  --frames videos/a_clip_r35_frames_chunk_002 \
  --salida salidas/zs \
  --volcar-cache cache \
  --clip-id a_clip_r35_frames_chunk_002 \
  --dispositivo cuda
```

Con un vídeo:

```bash
python main.py --video videos/clip.mp4 --salida salidas/zs --dispositivo cuda
```

Cada clip se escribe siempre en su subcarpeta de `--salida`, con el nombre de la carpeta de fotogramas, el del vídeo sin extensión o el de `--clip-id`. El ejemplo anterior deja todo en `salidas/zs/a_clip_r35_frames_chunk_002/`.

Varias carpetas de fotogramas, o varios vídeos, dentro de un mismo directorio:

```bash
python main.py --carpeta-frames videos --salida salidas/lote --dispositivo cuda --summary
python main.py --videos videos --salida salidas/lote --dispositivo cuda --summary
python main.py --process-all videos --salida salidas/lote --dispositivo cuda --summary --to-report
```

`--process-all` procesa, en ese directorio, tanto los vídeos sueltos como las subcarpetas de fotogramas. `--folder_frames_and_clips` hace lo mismo (vídeos + subcarpetas de frames en una sola carpeta).

### Varias personas: ancla desde `poses_full.npy`

En clips con más de una persona, YOLO detecta a todas y se les asigna un **`track_id` estable** (IoU + apariencia; en un merge YOLO las pistas costeán sin absorber un ID en otro). Con `--ancla-persona_auto_npy` el sujeto se siembra con las muñecas C1 de `poses_full.npy` (keypoints **4** y **5**, ≤ `--ancla-distancia`) y el ancla **bloquea ese `track_id`**: el overlay solo pinta a esa persona; las demás conservan ID interno para el matching en cruces. Si C1 llega tarde, la semilla se propaga hacia el frame 0. Sin ruta, busca `poses_full.npy` (o `poses_compat.npy` / `poses.npy`) en la carpeta de fotogramas.

```bash
python main.py \
  --frames videos/multi_004_chunk_001 \
  --salida salidas/multi_ancla \
  --ancla-persona_auto_npy \
  --ancla-distancia 140 \
  --dispositivo cuda \
  --summary
```

Varias carpetas `multi*` de golpe (`--carpeta-frames` recorre **todas** las subcarpetas con fotogramas; en cada una carga su propio `poses_full.npy`):

```bash
python main.py \
  --carpeta-frames videos \
  --salida salidas/multi_lote \
  --ancla-persona_auto_npy \
  --ancla-distancia 140 \
  --dispositivo cuda \
  --summary --to-report
```

Al arrancar imprime `Procesando N clips con --ancla-persona_auto_npy …`. Si usas `--frames videos` y `videos/` no tiene jpg/png sueltos pero sí subcarpetas (`multi_*`), se comporta igual que `--carpeta-frames`.

Si hay `frames_meta.json` con `source_index`, esa fila indexa el NPY (JPEG a 3 fps sobre pose a 12 fps). Si no, se remuestrea de forma uniforme. Las coordenadas normalizadas [0, 1] se pasan a píxeles con el tamaño del fotograma.

`--summary` añade `summary.json`. Las etiquetas van en inglés: `reliable`, `hands` (`left` y `right`), `had_object`, `present_at_end`, `alarm` y `alarm_reason`, sin el detalle de cada fotograma. Con varios clips, `salidas/lote/summary.json` los junta.

`--to-report` escribe `files_processed.txt` en el directorio de salida, separado por `;`:

```text
video_name;alarm_reason
toma.mp4;hidden_on_body
carpeta_de_frames;empty_hand
```

`video_name` es el archivo de vídeo o el nombre de la carpeta de fotogramas. `alarm_reason` es el motivo de la alarma.

El JSON completo queda en `agarre.json` y cada fotograma anotado en `frames/`, con el mismo nombre que el de entrada. Los campos van en inglés, igual que en `summary.json`.

Para repetir filtros y seguimiento sin volver a llamar a la GPU:

```bash
python main.py --desde-cache --cache cache --clip-id a_clip_r35_frames_chunk_002 --salida salidas/replay
```

## Pruebas

No usan GPU ni vídeos:

```bash
pytest
```

## Alarma

| `alarma` | Cuándo |
|---|---|
| `sostener` | Hubo un objeto fiable y el track acaba pegado al cuerpo con las palmas vacías **y el sujeto sigue en escena** |
| `retirar` | Mano vacía; objeto sigue en mano; se separa del cuerpo; o la persona **sale de escena** con el objeto (`sale_de_escena` / `exits_frame`) |
| `sin_cambio` | La pose o SAM 3 no fueron fiables. El aviso previo no se toca |
