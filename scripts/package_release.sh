#!/usr/bin/env bash
# Compila o executável Rust de produção (LTO + strip) e empacota um bundle Linux autossuficiente
# (ZERO código-fonte, ZERO HTML solto, ZERO Python/PyTorch).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$REPO_DIR/dist"
PKG_NAME="tensx-linux-x86_64-cuda12"
STAGE="$DIST_DIR/$PKG_NAME"

echo "[package] Compilando binário de produção (LTO + strip)..."
(cd "$REPO_DIR/engine" && cargo build --release --bin tensx)

rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/lib"

cp "$REPO_DIR/engine/target/release/tensx" "$STAGE/bin/tensx-bin"
chmod +x "$STAGE/bin/tensx-bin"

# Copia apenas as 4 libs CUDA runtime necessárias (libnvrtc, libnvrtc-builtins, libcublas, libcublasLt)
copied=0
for pat in "libnvrtc.so.12*" "libnvrtc-builtins.so*" "libcublas.so.12*" "libcublasLt.so.12*"; do
  for f in "$REPO_DIR"/.venv-cuda/lib/python*/site-packages/nvidia/*/lib/$pat /usr/local/cuda/lib64/$pat /usr/lib/x86_64-linux-gnu/$pat; do
    if [[ -f "$f" ]]; then
      cp -Ln "$f" "$STAGE/lib/" 2>/dev/null || true
      copied=$((copied + 1))
    fi
  done
done

cat > "$STAGE/tensx" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$SELF_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$SELF_DIR/bin/tensx-bin" "$@"
EOF
chmod +x "$STAGE/tensx"

# Também mantém bin/tensx para compatibilidade com caminhos antigos
ln -sf "../tensx" "$STAGE/bin/tensx"

cp "$REPO_DIR/docs/GUIA_DE_USO.md" "$STAGE/GUIA_DE_USO.md"
tar -C "$DIST_DIR" -czf "$DIST_DIR/$PKG_NAME.tar.gz" "$PKG_NAME"
(cd "$DIST_DIR" && sha256sum "$PKG_NAME.tar.gz" > SHA256SUMS.txt)

echo "[package] Executável de produção: $STAGE/bin/tensx-bin ($(du -h "$STAGE/bin/tensx-bin" | cut -f1))"
echo "[package] Pasta standalone pronta: $STAGE/tensx ($copied libs CUDA em lib/)"
echo "[package] Tarball release: $DIST_DIR/$PKG_NAME.tar.gz"
ls -lh "$DIST_DIR/$PKG_NAME.tar.gz" "$STAGE/bin/tensx-bin"
cat "$DIST_DIR/SHA256SUMS.txt"
