#!/usr/bin/env bash
# Abre o Studio de desenvolvimento localmente e restaura o serviço original ao sair.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Uso: $0 /caminho/modelo.tensx [/caminho/diretorio-de-modelos]" >&2
  exit 2
fi
bundle="$(realpath "$1")"
models_args=()
if [[ $# == 2 ]]; then
  models_dir="$(realpath "$2")"
  [[ -d "$models_dir" ]] || { echo "Diretório de modelos inválido." >&2; exit 2; }
  models_args=(--models-dir "$models_dir")
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
binary="$root/engine/target/release/tensx"
[[ -e "$bundle" && -x "$binary" ]] || { echo "Pacote ou binário de release ausente." >&2; exit 2; }
port="${TENSX_DEV_PORT:-19473}"
[[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1024 && port <= 65535 )) || { echo "Porta inválida." >&2; exit 2; }
python3 - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY

state="${TENSX_DEV_STATE:-$HOME/.local/share/tensx-dev}"
runtime_lib="$HOME/.local/share/tensx-runtime/lib"
restore=0
child=""
cleanup() {
  if [[ -n "$child" ]]; then
    kill "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  if (( restore )); then
    echo "Restaurando tensx.service..."
    systemctl --user start tensx.service || echo "Falha ao iniciar tensx.service." >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if systemctl --user is-active --quiet tensx.service; then
  curl -fsS --max-time 5 http://127.0.0.1:11434/health |
    python3 -c 'import json,sys; assert json.load(sys.stdin)["queue_in_flight"] == 0' ||
    { echo "Serviço ocupado ou indisponível. Tente novamente quando estiver pronto." >&2; exit 1; }
  restore=1
  systemctl --user stop tensx.service
fi
mkdir -p "$state/home" "$state/config" "$state/data"
echo "Studio de desenvolvimento em http://127.0.0.1:$port"
echo "Encerre com Ctrl+C para restaurar o serviço anterior."
HOME="$state/home" XDG_CONFIG_HOME="$state/config" XDG_DATA_HOME="$state/data" \
  TENSX_HOME="$state" LD_LIBRARY_PATH="$runtime_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$binary" serve "$bundle" "${models_args[@]}" --host 127.0.0.1 --port "$port" --max-seq 2048 \
  --expert-cache 0 --db-path "$state/studio.db" &
child=$!
wait "$child"
child=""
