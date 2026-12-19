#!/usr/bin/env bash
set -euo pipefail

: "${TENSX_MODEL:?Defina TENSX_MODEL com o caminho do bundle}"
: "${TENSX_API_KEY:?Defina TENSX_API_KEY com uma chave de API}"
if [[ ! -e "$TENSX_MODEL" || ${#TENSX_API_KEY} -lt 24 || "$TENSX_API_KEY" == substitua-* || "$TENSX_API_KEY" =~ [[:space:]] ]]; then
  echo "Bundle inexistente ou chave inválida. Use uma chave aleatória com pelo menos 24 caracteres." >&2
  exit 1
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
binary="${TENSX_BIN:-$script_dir/../engine/target/release/tensx}"
if [[ ! -x "$binary" && -z "${TENSX_BIN:-}" ]]; then
  if [[ -x "$script_dir/tensx" ]]; then
    binary="$script_dir/tensx"
  else
    binary="$(command -v tensx || true)"
  fi
fi
if [[ ! -x "$binary" ]]; then
  echo "Executável TensX indisponível. Defina TENSX_BIN." >&2
  exit 1
fi

max_seq="${TENSX_MAX_SEQ:-2048}"
cache="${TENSX_EXPERT_CACHE:-1050}"
queue="${TENSX_MAX_QUEUE:-8}"
port="${TENSX_PORT:-11434}"
for value in "$max_seq" "$cache" "$queue" "$port"; do
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "Configuração numérica inválida." >&2
    exit 1
  fi
done
if [[ "${TENSX_PREWARM:-0}" != 0 && "${TENSX_PREWARM:-0}" != 1 ]]; then
  echo "TENSX_PREWARM deve ser 0 ou 1." >&2
  exit 1
fi

# Não herdar opções experimentais do processo que iniciou o serviço.
for variable in ${!TENSX_MOE_@}; do unset "$variable"; done
unset TENSX_QWEN4_SERIAL_PREFILL

args=(serve "$TENSX_MODEL" --inference-only --spec-k 0
  --host "${TENSX_HOST:-127.0.0.1}" --port "$port"
  --max-seq "$max_seq" --expert-cache "$cache" --max-queue "$queue"
  --name "${TENSX_NAME:-tensx-production}")
if [[ "${TENSX_PREWARM:-0}" == 1 ]]; then args+=(--prewarm); fi
if [[ -n "${TENSX_DB_PATH:-}" ]]; then args+=(--db-path "$TENSX_DB_PATH"); fi
exec "$binary" "${args[@]}"
