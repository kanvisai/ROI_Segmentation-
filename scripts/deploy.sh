#!/usr/bin/env bash
# Pull/build and docker compose up -d for kanvis-segmentation.
set -euo pipefail

CALLER_PWD="$(pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.segmentation.yml}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
DEFAULT_WEIGHTS_REL="pesos/yolo26n-pose.pt"

if [[ ! -f "$COMPOSE_FILE" ]]; then
  echo "FAIL missing $COMPOSE_FILE" >&2
  exit 1
fi

_abs_path() {
  local p="$1"
  local dir base
  dir="$(cd "$(dirname "$p")" && pwd)"
  base="$(basename "$p")"
  printf '%s/%s\n' "$dir" "$base"
}

if [[ -z "${YOLO_WEIGHTS:-}" ]]; then
  if [[ -f "$CALLER_PWD/$DEFAULT_WEIGHTS_REL" ]]; then
    YOLO_WEIGHTS="$CALLER_PWD/$DEFAULT_WEIGHTS_REL"
  elif [[ -f "$ROOT/$DEFAULT_WEIGHTS_REL" ]]; then
    YOLO_WEIGHTS="$ROOT/$DEFAULT_WEIGHTS_REL"
  else
    echo "FAIL YOLO_WEIGHTS no definida y no existe ./$DEFAULT_WEIGHTS_REL" >&2
    echo "     export YOLO_WEIGHTS=pesos/yolo26n-pose.pt   # relativa al cwd" >&2
    exit 1
  fi
elif [[ "$YOLO_WEIGHTS" != /* ]]; then
  YOLO_WEIGHTS="$CALLER_PWD/$YOLO_WEIGHTS"
fi

if [[ ! -f "$YOLO_WEIGHTS" ]]; then
  echo "FAIL YOLO_WEIGHTS no es un fichero: $YOLO_WEIGHTS" >&2
  exit 1
fi

# Absoluta solo para el volumen de compose.
export YOLO_WEIGHTS="$(_abs_path "$YOLO_WEIGHTS")"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN compose -f $COMPOSE_FILE config (YOLO_WEIGHTS=$YOLO_WEIGHTS)"
  docker compose -f "$COMPOSE_FILE" config >/dev/null
  echo "PASS deploy (dry-run, stack not started)"
  exit 0
fi

if [[ "$SKIP_BUILD" != "1" ]]; then
  bash "$ROOT/scripts/build.sh"
fi

docker compose -f "$COMPOSE_FILE" up -d
echo "PASS deploy (YOLO_WEIGHTS=$YOLO_WEIGHTS)"
