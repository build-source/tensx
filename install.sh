#!/usr/bin/env bash
# Per-user installation. Model files and service configuration are never removed.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
profile=studio
prefix="${HOME}/.local"
binary=""
source_html=""
expected=""
action=install
service_config=""
cuda_dirs=()
usage() {
  echo "Uso: ./install.sh [--profile headless|studio] [--prefix DIR] [--binary FILE] [--sha256 HASH] [--studio-source FILE] [--cuda-lib-dir DIR] [--service-config FILE] [--rollback|--uninstall]"
}
while (($#)); do
  case "$1" in
    --profile|--prefix|--binary|--sha256|--studio-source|--service-config|--cuda-lib-dir)
      (($# >= 2)) || { usage >&2; exit 2; }
      case "$1" in
        --profile) profile="$2";; --prefix) prefix="$2";; --binary) binary="$2";;
        --sha256) expected="$2";; --studio-source) source_html="$2";; --service-config) service_config="$2";; --cuda-lib-dir) cuda_dirs+=("$2");;
      esac
      shift 2;;
    --rollback) action=rollback; shift;;
    --uninstall) action=uninstall; shift;;
    --help|-h) usage; exit 0;;
    *) usage >&2; exit 2;;
  esac
done
[[ "$profile" == headless || "$profile" == studio ]] || { usage >&2; exit 2; }
[[ "$prefix" == /* && "$prefix" != / ]] || { echo "Use um prefixo absoluto diferente de /." >&2; exit 2; }
runtime="$prefix/lib/tensx"
home_dir="$prefix/share/tensx"
export TENSX_HOME="$home_dir"
installed="$runtime/tensx"
previous="$runtime/previous"
if [[ "$action" == uninstall ]]; then
  [[ -f "$runtime/.managed" ]] || { echo "Instalação gerenciada não encontrada." >&2; exit 1; }
  echo "Removendo executável e atalho. Modelos, configurações e logs serão preservados."
  rm -f -- "$prefix/bin/tensx" "$installed" "$runtime/.managed"
  rm -rf -- "$previous"
  exit 0
fi
swap_previous() {
  if [[ -f "$previous/legacy-wrapper" && -x "$installed" ]]; then
    install -m 755 "$previous/legacy-wrapper" "$prefix/bin/tensx"
    rm -f -- "$installed" "$runtime/.managed"
    rm -rf -- "$home_dir/components"
    if [[ -d "$previous/components" ]]; then cp -a -- "$previous/components" "$home_dir/components"; fi
    rm -rf -- "$previous"
    echo "Atalho legado restaurado. Reinicie o serviço se necessário."
    return
  fi
  [[ -x "$installed" && -x "$previous/tensx" ]] || { echo "Backup anterior indisponível." >&2; exit 1; }
  local swap
  swap="$(mktemp -d "$runtime/swap.XXXXXX")"
  cp -a -- "$installed" "$swap/tensx"
  if [[ -d "$home_dir/components" ]]; then cp -a -- "$home_dir/components" "$swap/components"; fi
  install -m 755 "$previous/tensx" "$runtime/tensx.new"
  mv -f -- "$runtime/tensx.new" "$installed"
  mkdir -p "$home_dir"
  rm -rf -- "$home_dir/components"
  if [[ -d "$previous/components" ]]; then cp -a -- "$previous/components" "$home_dir/components"; fi
  rm -rf -- "$previous"
  mv -- "$swap" "$previous"
  echo "Versão anterior restaurada. Reinicie o serviço, se estiver ativo."
}
if [[ "$action" == rollback ]]; then swap_previous; exit 0; fi
if [[ -z "$binary" && -x "$repo_dir/tensx" ]]; then binary="$repo_dir/tensx"; fi
if [[ "$profile" == studio && -z "$source_html" && -f "$repo_dir/studio.html" ]]; then
  source_html="$repo_dir/studio.html"
fi
if [[ -z "$binary" ]]; then
  command -v cargo >/dev/null || { echo "Cargo não encontrado. Use --binary." >&2; exit 1; }
  if [[ "$profile" == headless ]]; then
    (cd "$repo_dir/engine" && cargo build --locked --release -p tensx-cli --no-default-features --bin tensx)
  else
    (cd "$repo_dir/engine" && cargo build --locked --release -p tensx-cli --bin tensx)
  fi
  binary="$repo_dir/engine/target/release/tensx"
fi
[[ -x "$binary" ]] || { echo "Executável inválido: $binary" >&2; exit 1; }
if [[ -n "$expected" ]]; then
  actual="$(sha256sum "$binary" | cut -d' ' -f1)"
  [[ "${actual,,}" == "${expected,,}" ]] || { echo "SHA-256 do executável inválido." >&2; exit 1; }
fi
if [[ "$profile" == headless ]]; then
  "$binary" doctor --json | grep -Eq '"bundled"[[:space:]]*:[[:space:]]*false' ||
    { echo "O binário fornecido inclui Studio. Use uma compilação --no-default-features." >&2; exit 1; }
fi
mkdir -p -- "$runtime" "$prefix/bin" "$home_dir"
legacy=0
if [[ -e "$prefix/bin/tensx" && ! -f "$runtime/.managed" ]]; then
  if [[ -f "$prefix/bin/tensx" ]] && grep -q 'tensx-runtime' "$prefix/bin/tensx"; then
    legacy=1
  else
    echo "Atalho existente sem marca de gerenciamento. Escolha outro prefixo." >&2; exit 1
  fi
fi
if [[ -e "$installed" && ! -f "$runtime/.managed" ]]; then
  echo "Destino existente sem marca de gerenciamento." >&2; exit 1
fi
stage="$(mktemp -d "$runtime/stage.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
install -m 755 "$binary" "$stage/tensx"
# The default source installation retains the CUDA runtime discovery of the legacy installer.
if [[ "$prefix" == "$HOME/.local" && ${#cuda_dirs[@]} -eq 0 ]]; then
  for dir in "$repo_dir"/.venv-cuda/lib/python*/site-packages/nvidia/*/lib; do
    [[ ! -d "$dir" ]] || cuda_dirs+=("$dir")
  done
fi
for dir in "${cuda_dirs[@]}"; do
  [[ -d "$dir" ]] || { echo "Diretório CUDA inválido: $dir" >&2; exit 1; }
  mkdir -p "$runtime/lib"
  for lib in "$dir"/libnvrtc.so.12* "$dir"/libnvrtc-builtins.so* "$dir"/libcublas.so.12* "$dir"/libcublasLt.so.12*; do
    if [[ -f "$lib" && ! -e "$runtime/lib/${lib##*/}" ]]; then cp -L -- "$lib" "$runtime/lib/"; fi
  done
done
# Save the component state before changing it.
if [[ -d "$home_dir/components" ]]; then cp -a -- "$home_dir/components" "$stage/components"; fi
component_changed=0
binary_replaced=0
cleanup_stage() {
  local code=$?
  if ((code != 0 && binary_replaced)); then
    if [[ -x "$previous/tensx" ]]; then
      install -m 755 "$previous/tensx" "$runtime/tensx.restore"
      mv -f -- "$runtime/tensx.restore" "$installed"
    else
      rm -f -- "$installed"
      if [[ -f "$previous/legacy-wrapper" ]]; then install -m 755 "$previous/legacy-wrapper" "$prefix/bin/tensx"; fi
    fi
  fi
  if ((code != 0 && component_changed)); then
    rm -rf -- "$home_dir/components"
    if [[ -d "$stage/components" ]]; then cp -a -- "$stage/components" "$home_dir/components"; fi
  fi
  rm -rf -- "$stage"
}
trap cleanup_stage EXIT
component_changed=1
if [[ "$profile" == studio ]]; then
  if [[ -n "$source_html" ]]; then
    "$stage/tensx" component install studio --source "$source_html"
  else
    "$stage/tensx" component install studio
  fi
fi
if [[ -x "$installed" || "$legacy" == 1 ]]; then
  rm -rf -- "$previous"
  mkdir -p "$previous"
  if [[ -x "$installed" ]]; then cp -a -- "$installed" "$previous/tensx"; fi
  if [[ "$legacy" == 1 ]]; then cp -a -- "$prefix/bin/tensx" "$previous/legacy-wrapper"; fi
  if [[ -d "$stage/components" ]]; then cp -a -- "$stage/components" "$previous/components"; fi
fi
if [[ "$profile" == headless ]]; then "$stage/tensx" component remove studio; fi
mv -f -- "$stage/tensx" "$installed"
binary_replaced=1
cat > "$stage/tensx-wrapper" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
prefix="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TENSX_HOME="${TENSX_HOME:-$prefix/share/tensx}"
export LD_LIBRARY_PATH="$prefix/lib/tensx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$prefix/lib/tensx/tensx" "$@"
WRAPPER
install -m 755 "$stage/tensx-wrapper" "$prefix/bin/tensx"
touch "$runtime/.managed"
component_changed=0
if [[ -n "$service_config" ]]; then
  "$prefix/bin/tensx" service configure --file "$service_config"
  "$prefix/bin/tensx" service install
fi
echo "TensX $profile instalado em $prefix/bin/tensx"
echo "Atualize com este instalador. Use --rollback para restaurar o executável anterior."
