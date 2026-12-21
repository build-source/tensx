#!/usr/bin/env bash
# Build portable Linux profiles locally. Requires Rust and the system linker.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(uname -s)" == Linux ]] || { echo "Use este script no Linux." >&2; exit 1; }
target_dir="${CARGO_TARGET_DIR:-$root/engine/target}"
[[ "$target_dir" == /* ]] || target_dir="$root/engine/$target_dir"
export CARGO_TARGET_DIR="$target_dir"
version="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$root/engine/Cargo.toml" | head -n 1)"
[[ -n "$version" ]] || { echo "Versão não encontrada." >&2; exit 1; }
out="${1:-$root/dist/releases/$version}"
mkdir -p -- "$out"
out="$(cd -- "$out" && pwd)"
stage="$(mktemp -d "$out/.stage.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
arch="$(uname -m)"
studio="tensx-studio-$version-linux-$arch"
headless="tensx-headless-$version-linux-$arch"

prepare_profile() {
  local name="$1"
  mkdir -p "$stage/$name/docs"
  install -m 755 "$target_dir/release/tensx" "$stage/$name/tensx"
  install -m 755 "$root/install.sh" "$stage/$name/install.sh"
  cp "$root/LICENSE" "$root/AGENTS.md" "$root/llms.txt" "$root/requirements-voice.txt" "$stage/$name/"
  cp "$root/scripts/setup-voice.py" "$stage/$name/"
  cp "$root/docs/HEADLESS_STUDIO.md" "$root/docs/COMMAND_REFERENCE.md" "$root/docs/GEOGRAPHIC_REFERENCE.md" "$stage/$name/docs/"
  cp -R "$root/docs/reference" "$root/docs/integrations" "$stage/$name/docs/"
}

(cd "$root/engine" && cargo build --locked --release -p tensx-cli --bin tensx)
prepare_profile "$studio"
"$stage/$studio/tensx" component export studio --output "$stage/$studio/studio.html"
mkdir -p "$stage/$headless"
cp "$stage/$studio/studio.html" "$stage/$headless/studio.html"
(cd "$root/engine" && cargo build --locked --release -p tensx-cli --no-default-features --bin tensx)
prepare_profile "$headless"
"$stage/$headless/tensx" doctor --json | grep -Eq '"bundled"[[:space:]]*:[[:space:]]*false'
for name in "$studio" "$headless"; do
  tar -C "$stage" -czf "$stage/$name.tar.gz" "$name"
  (cd "$stage" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
  mv -f -- "$stage/$name.tar.gz" "$stage/$name.tar.gz.sha256" "$out/"
done
if [[ "$arch" == x86_64 ]]; then
  # Keep the archive name and layout used by the updater in older Studio versions.
  mkdir -p "$stage/tensx-linux-x86_64"
  tar -xzf "$out/$studio.tar.gz" -C "$stage"
  install -m 755 "$stage/$studio/tensx" "$stage/tensx-linux-x86_64/tensx"
  tar -C "$stage" -czf "$stage/tensx-linux-x86_64.tar.gz" tensx-linux-x86_64
  (cd "$stage" && sha256sum tensx-linux-x86_64.tar.gz > tensx-linux-x86_64.sha256)
  mv -f -- "$stage/tensx-linux-x86_64.tar.gz" "$stage/tensx-linux-x86_64.sha256" "$out/"
fi
echo "Pacotes locais e hashes disponíveis em $out"
