#!/usr/bin/env bash
set -euo pipefail

: "${WMAP_MODEL:?Defina WMAP_MODEL com o caminho do bundle}"
: "${WMAP_API_KEY:?Defina WMAP_API_KEY com uma chave de API}"
if [[ ! -e "$WMAP_MODEL" || ${#WMAP_API_KEY} -lt 24 || "$WMAP_API_KEY" == substitua-* || "$WMAP_API_KEY" =~ [[:space:]] ]]; then
  echo "Bundle inexistente ou chave inválida. Use uma chave aleatória com pelo menos 24 caracteres." >&2
  exit 1
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
binary="${WMAP_BIN:-$script_dir/../engine/target/release/wmap}"
if [[ ! -x "$binary" && -z "${WMAP_BIN:-}" ]]; then
  if [[ -x "$script_dir/wmap" ]]; then
    binary="$script_dir/wmap"
  else
    binary="$(command -v wmap || true)"
  fi
fi
if [[ ! -x "$binary" ]]; then
  echo "Executável WMap indisponível. Defina WMAP_BIN." >&2
  exit 1
fi

max_seq="${WMAP_MAX_SEQ:-2048}"
cache="${WMAP_EXPERT_CACHE:-1050}"
queue="${WMAP_MAX_QUEUE:-8}"
port="${WMAP_PORT:-11434}"
for value in "$max_seq" "$cache" "$queue" "$port"; do
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "Configuração numérica inválida." >&2
    exit 1
  fi
done
if [[ "${WMAP_PREWARM:-0}" != 0 && "${WMAP_PREWARM:-0}" != 1 ]]; then
  echo "WMAP_PREWARM deve ser 0 ou 1." >&2
  exit 1
fi

# Não herdar opções experimentais do processo que iniciou o serviço.
for variable in ${!WMAP_MOE_@}; do unset "$variable"; done
unset WMAP_QWEN4_SERIAL_PREFILL

args=(serve "$WMAP_MODEL" --inference-only --spec-k 0
  --host "${WMAP_HOST:-127.0.0.1}" --port "$port"
  --max-seq "$max_seq" --expert-cache "$cache" --max-queue "$queue"
  --name "${WMAP_NAME:-wmap-production}")
if [[ "${WMAP_PREWARM:-0}" == 1 ]]; then args+=(--prewarm); fi
if [[ -n "${WMAP_DB_PATH:-}" ]]; then args+=(--db-path "$WMAP_DB_PATH"); fi
exec "$binary" "${args[@]}"
