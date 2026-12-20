#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
config="$root/configs/ingestion.yaml"
image="$(awk -F': *' '/^grobid_image:/{print $2; exit}' "$config" | tr -d '"' | tr -d "'")"
if [[ -z "$image" ]]; then
  echo "grobid_image est absent de configs/ingestion.yaml." >&2
  exit 1
fi
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker pull "$image"
fi
if ! docker ps --format '{{.Names}}' | grep -qx 'grobid-rke'; then
  if docker ps -a --format '{{.Names}}' | grep -qx 'grobid-rke'; then
    docker start grobid-rke >/dev/null
  else
    docker run -d --name grobid-rke --init --ulimit core=0 -p 8070:8070 "$image" >/dev/null
  fi
fi
alive=0
for _ in $(seq 1 90); do
  if curl -fsS --max-time 5 http://localhost:8070/api/isalive | grep -qi '^true$'; then
    alive=1
    break
  fi
  sleep 2
done
if [[ "$alive" -ne 1 ]]; then
  echo "GROBID n'est pas disponible sur http://localhost:8070/api/isalive." >&2
  exit 1
fi
version="$(curl -fsS --max-time 10 http://localhost:8070/api/version)"
echo "GROBID prêt. image=$image version=$version"
