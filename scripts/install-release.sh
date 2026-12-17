#!/usr/bin/env sh
# Instalador 1-linha do WMap para Linux x86_64 (baixa a última Release oficial do GitHub)
# Uso padrão:
#   curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh
# Instalar + iniciar automaticamente junto com o Linux (systemd --user):
#   curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh -s -- --autostart
# Apenas ativar início automático (se já instalou via .deb):
#   curl -fsSL https://raw.githubusercontent.com/build-source/wmap/main/scripts/install-release.sh | sh -s -- --only-autostart
set -eu

REPO="build-source/wmap"
INSTALL_DIR="${WMAP_INSTALL_DIR:-$HOME/.local/bin}"
MODELS_DIR="${WMAP_MODELS_DIR:-$HOME/.local/share/wmap/models}"
PORT="${WMAP_PORT:-11434}"
AUTOSTART="${WMAP_AUTOSTART:-0}"
ONLY_AUTOSTART=0

for arg in "$@"; do
  case "$arg" in
    --autostart) AUTOSTART=1 ;;
    --only-autostart) AUTOSTART=1; ONLY_AUTOSTART=1 ;;
    --help|-h)
      echo "Uso: install-release.sh [--autostart] [--only-autostart]"
      exit 0
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" != "Linux" ]; then
  echo "Erro: este instalador é para Linux (detectado: $OS)." >&2
  echo "No Windows (PowerShell), execute:" >&2
  echo "  irm https://raw.githubusercontent.com/${REPO}/main/scripts/install-release.ps1 | iex" >&2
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

WMAP_BIN=""

if [ "$ONLY_AUTOSTART" -eq 0 ]; then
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
  mkdir -p "$INSTALL_DIR" "$MODELS_DIR"
  install -m 0755 "${TMP_DIR}/wmap-linux-x86_64/wmap" "${INSTALL_DIR}/wmap"
  WMAP_BIN="${INSTALL_DIR}/wmap"

  echo ""
  echo "WMap instalado com sucesso em: ${WMAP_BIN}"
  "${WMAP_BIN}" --version || true

  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      echo ""
      echo "Aviso: adicione ${INSTALL_DIR} ao seu PATH (~/.bashrc ou ~/.zshrc):"
      echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
      ;;
  esac
else
  mkdir -p "$MODELS_DIR"
  if command -v wmap >/dev/null 2>&1; then
    WMAP_BIN="$(command -v wmap)"
  elif [ -x "/usr/bin/wmap" ]; then
    WMAP_BIN="/usr/bin/wmap"
  elif [ -x "${INSTALL_DIR}/wmap" ]; then
    WMAP_BIN="${INSTALL_DIR}/wmap"
  else
    echo "Erro: binário 'wmap' não encontrado. Instale antes via .deb ou sem --only-autostart." >&2
    exit 1
  fi
fi

if [ "$AUTOSTART" -eq 1 ]; then
  if ! command -v systemctl >/dev/null 2>&1; then
    echo "Aviso: systemctl não encontrado; não foi possível configurar systemd --user." >&2
  else
    UNIT_DIR="$HOME/.config/systemd/user"
    UNIT_FILE="${UNIT_DIR}/wmap.service"
    mkdir -p "$UNIT_DIR"
    cat > "$UNIT_FILE" <<EOF
[Unit]
Description=WMap Studio & Native Rust+CUDA Inference Server
After=network.target

[Service]
Type=simple
ExecStart=${WMAP_BIN} serve --models-dir ${MODELS_DIR} --port ${PORT} --max-seq 16384 --expert-cache 1050 --prewarm --spec-k 1 --max-queue 8
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now wmap.service
    echo ""
    echo "Serviço automático ativado (systemd --user): ${UNIT_FILE}"
    echo "  Status : systemctl --user status wmap"
    echo "  Logs   : journalctl --user -u wmap -f"
    echo "  Desativar: systemctl --user disable --now wmap"
    echo "  (Opcional p/ rodar antes do login gráfico: sudo loginctl enable-linger \"\$USER\")"
  fi
fi

echo ""
echo "Como começar agora:"
if [ "$AUTOSTART" -eq 1 ]; then
  echo "  1. Abra no navegador: http://127.0.0.1:${PORT}/"
  echo "  2. Clique em 'Modelos' no topo para baixar modelos .wmap direto do Hugging Face!"
else
  echo "  1. Inicie o servidor + WMap Studio:"
  echo "     wmap serve"
  echo "  2. Abra no navegador: http://127.0.0.1:${PORT}/"
  echo "  3. Clique em 'Modelos' no topo para baixar modelos .wmap direto do Hugging Face!"
fi
