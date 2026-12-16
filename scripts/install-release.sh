#!/usr/bin/env sh
# Instalador 1-linha do WMap para Linux x86_64 (baixa a última Release oficial do GitHub)
# Uso: curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh
set -eu

REPO="build-source/wmap"
INSTALL_DIR="${WMAP_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" != "Linux" ]; then
  echo "Erro: este instalador é para Linux (detectado: $OS)." >&2
  echo "No Windows, baixe wmap-windows-x86_64.zip em https://github.com/${REPO}/releases" >&2
  exit 1
fi

if [ "$ARCH" != "x86_64" ] && [ "$ARCH" != "amd64" ]; then
  echo "Erro: arquitetura suportada atualmente é x86_64 (detectada: $ARCH)." >&2
  exit 1
fi

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Erro: comando obrigatório não encontrado: $1" >&2
    exit 1
  fi
}

need_cmd curl
need_cmd tar

if [ -n "${WMAP_VERSION:-}" ]; then
  TAG="$WMAP_VERSION"
  case "$TAG" in
    v*) ;;
    *) TAG="v$TAG" ;;
  esac
  BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
else
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

TARBALL="wmap-linux-x86_64.tar.gz"
SHAFILE="wmap-linux-x86_64.sha256"

echo "Baixando WMap (${BASE_URL}/${TARBALL})..."
curl -fL --progress-bar "${BASE_URL}/${TARBALL}" -o "${TMP_DIR}/${TARBALL}"
curl -fsSL "${BASE_URL}/${SHAFILE}" -o "${TMP_DIR}/${SHAFILE}"

if command -v sha256sum >/dev/null 2>&1; then
  echo "Verificando integridade SHA-256..."
  (cd "$TMP_DIR" && sha256sum -c "$SHAFILE")
fi

tar -xzf "${TMP_DIR}/${TARBALL}" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR"
install -m 0755 "${TMP_DIR}/wmap-linux-x86_64/wmap" "${INSTALL_DIR}/wmap"

echo ""
echo "WMap instalado com sucesso em: ${INSTALL_DIR}/wmap"
"${INSTALL_DIR}/wmap" --version || true

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Aviso: adicione ${INSTALL_DIR} ao seu PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Próximos passos:"
echo "  1. Baixe um modelo .wmap do Hugging Face:"
echo "     hf download buildsource/Qwen3-0.6B-WMap qwen3-0.6b-wmap.wmap --local-dir ./models"
echo "  2. Inicie o WMap Studio + API Ollama/OpenAI em http://127.0.0.1:11434/ :"
echo "     wmap serve ./models/qwen3-0.6b-wmap.wmap --port 11434"
