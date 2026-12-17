#!/usr/bin/env bash
# Instala o executável de produção `wmap` de forma independente em ~/.local/share/wmap-runtime
# (ZERO dependência do código-fonte ou .venv-cuda em runtime!), o comando global ~/.local/bin/wmap
# e o serviço systemd --user (~/.config/systemd/user/wmap.service).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_SRC="$REPO_DIR/engine/target/release/wmap"
RUNTIME_DIR="$HOME/.local/share/wmap-runtime"

if [[ ! -x "$BIN_SRC" ]]; then
  echo "[wmap-install] Compilando binário de produção (LTO + strip)..."
  (cd "$REPO_DIR/engine" && cargo build --release --bin wmap)
fi

mkdir -p "$HOME/.local/bin" "$HOME/.config/systemd/user" "$RUNTIME_DIR/bin" "$RUNTIME_DIR/lib"

# Instala binário compilado de produção (stripped) fora da árvore de código-fonte
install -m 755 "$BIN_SRC" "$RUNTIME_DIR/bin/wmap-bin"

# Copia as 4 bibliotecas CUDA runtime necessárias para dentro do runtime isolado
for pat in "libnvrtc.so.12*" "libnvrtc-builtins.so*" "libcublas.so.12*" "libcublasLt.so.12*"; do
  for f in "$REPO_DIR"/.venv-cuda/lib/python*/site-packages/nvidia/*/lib/$pat /usr/local/cuda/lib64/$pat /usr/lib/x86_64-linux-gnu/$pat; do
    if [[ -f "$f" ]]; then
      cp -Ln "$f" "$RUNTIME_DIR/lib/" 2>/dev/null || true
    fi
  done
done

cat > "$HOME/.local/bin/wmap" <<EOF
#!/usr/bin/env bash
# Executável global de produção WMap (runtime isolado em ~/.local/share/wmap-runtime)
set -euo pipefail
RUNTIME_DIR="$RUNTIME_DIR"
export LD_LIBRARY_PATH="\$RUNTIME_DIR/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "\$RUNTIME_DIR/bin/wmap-bin" "\$@"
EOF
chmod +x "$HOME/.local/bin/wmap"

cat > "$HOME/.config/systemd/user/wmap.service" <<EOF
[Unit]
Description=WMap Native Rust+CUDA Inference Server (Qwen4-35B-A3B BF16 Lossless)
After=network.target

[Service]
Type=simple
WorkingDirectory=$REPO_DIR
ExecStart=$HOME/.local/bin/wmap serve $REPO_DIR/data/artifacts/qwen4-35b-a3b-wmap --models-dir $REPO_DIR/data/artifacts --port 11434 --max-seq 16384 --expert-cache 1050 --prewarm --spec-k 1 --max-queue 8 --name qwen4-35b-a3b-wmap
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

echo "[wmap-install] Runtime isolado instalado em: $RUNTIME_DIR (binário $(du -h "$RUNTIME_DIR/bin/wmap-bin" | cut -f1))"
echo "[wmap-install] Comando global instalado em: $HOME/.local/bin/wmap"
echo "[wmap-install] Serviço systemd instalado em: $HOME/.config/systemd/user/wmap.service"
if systemctl --user daemon-reload 2>/dev/null; then
  echo "[wmap-install] systemd --user recarregado! Use: systemctl --user start|stop|status|restart|enable wmap"
else
  echo "[wmap-install] Obs.: systemd --user não disponível nesta sessão; rode diretamente 'wmap serve ...'"
fi
