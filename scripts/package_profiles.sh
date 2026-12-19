#!/usr/bin/env bash
# Build portable Linux profiles locally. Requires Rust and the system linker.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(uname -s)" == Linux ]] || { echo "Use este script no Linux." >&2; exit 1; }
version="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$root/engine/Cargo.toml" | head -n 1)"
[[ -n "$version" ]] || { echo "Versão não encontrada." >&2; exit 1; }
out="${1:-$root/dist/releases/$version}"
mkdir -p -- "$out"
out="$(cd -- "$out" && pwd)"
stage="$(mktemp -d "$out/.stage.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
arch="$(uname -m)"
studio="wmap-studio-$version-linux-$arch"
headless="wmap-headless-$version-linux-$arch"

prepare_profile() {
  local name="$1"
  mkdir -p "$stage/$name/docs"
  install -m 755 "$root/engine/target/release/wmap" "$stage/$name/wmap"
  install -m 755 "$root/install.sh" "$stage/$name/install.sh"
  cp "$root/LICENSE" "$root/AGENTS.md" "$root/llms.txt" "$stage/$name/"
  cp "$root/docs/HEADLESS_STUDIO.md" "$root/docs/COMMAND_REFERENCE.md" "$stage/$name/docs/"
  cp -R "$root/docs/reference" "$root/docs/integrations" "$stage/$name/docs/"
}

(cd "$root/engine" && cargo build --locked --release -p wmap-cli --bin wmap)
prepare_profile "$studio"
"$stage/$studio/wmap" component export studio --output "$stage/$studio/studio.html"
mkdir -p "$stage/$headless"
cp "$stage/$studio/studio.html" "$stage/$headless/studio.html"
(cd "$root/engine" && cargo build --locked --release -p wmap-cli --no-default-features --bin wmap)
prepare_profile "$headless"
"$stage/$headless/wmap" doctor --json | grep -Eq '"bundled"[[:space:]]*:[[:space:]]*false'
for name in "$studio" "$headless"; do
  tar -C "$stage" -czf "$stage/$name.tar.gz" "$name"
  (cd "$stage" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
  mv -f -- "$stage/$name.tar.gz" "$stage/$name.tar.gz.sha256" "$out/"
done
echo "Pacotes locais e hashes disponíveis em $out"
