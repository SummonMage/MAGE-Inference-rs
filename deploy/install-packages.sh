#!/usr/bin/env bash
# Build the current upstream working trees, including uncommitted changes.
set -euo pipefail

die() { echo "install-packages: $*" >&2; exit 2; }
usage() {
    echo "Usage: $0 (--weights DIR | --studio-cache) [--sources DIR] [--dry-run] [executable ...]"
}

sources=$(cd "$(dirname "$0")/../.." && pwd)
packages=${MAGE_PACKAGES:-"$HOME/.local/share/mage-inference/packages"}
backend=${MAGE_BACKEND:-auto}
weights=
studio=false
dry_run=false
requested=()
while (($#)); do
    case $1 in
        --weights) weights=${2:?missing weights directory}; shift ;;
        --studio-cache) studio=true ;;
        --sources) sources=${2:?missing sources directory}; shift ;;
        --dry-run) dry_run=true ;;
        -h|--help) usage; exit ;;
        -*) die "unknown option: $1" ;;
        *) requested+=("$1") ;;
    esac
    shift
done
if $studio; then
    [[ -z $weights ]] || die "choose one weight source"
    weights="${XDG_CACHE_HOME:-$HOME/.cache}/arcana/models"
fi
[[ -n $weights ]] || die "supply --weights DIR or --studio-cache"
case $backend in auto|cpu|rocm|vulkan) ;; *) die "invalid MAGE_BACKEND: $backend" ;; esac
weights=$(realpath -ms -- "$weights")
sources=$(realpath -ms -- "$sources")
packages=$(realpath -ms -- "$packages")

# The texture and geometry workers in the same repository have separate manifests.
declare -A repos manifests
all=()
while read -r exe repo manifest; do
    repos[$exe]=$repo
    manifests[$exe]=${manifest:-mage-package.json}
    all+=("$exe")
done <<'WORKERS'
minilm MiniLM-rs
triposr TripoSR-rs
triposf TripoSF-rs
partcrafter PartCrafter-rs
direct3d-s2 Direct3D-S2-rs
trellis-texture TRELLIS.2-rs
direct3d-v3-texture Direct3D-V3-rs
ideogram Ideogram-rs
openmoss OpenMOSS-rs
z-image Z-Image-rs
wan22 Wan2.2-rs
ltx-video LTX-2.5-rs
moss-soundeffect MossSoundeffect-v2-rs
dasheng-audiogen Dasheng-AudioGen-rs
qwen3-vl Qwen3-VL-rs
trellis-mesh TRELLIS.2-rs mage-mesh.json
triposg-mesh TripoSG-rs mage-mesh.json
direct3d-refine Direct3D-V3-rs mage-mesh.json
hunyuan3d Hunyuan3D-rs
WORKERS
if ((${#requested[@]} == 0)); then requested=("${all[@]}"); fi

# Check the entire selection before starting any builds.
for exe in "${requested[@]}"; do
    [[ -n $exe && -v repos[$exe] ]] || die "unknown executable: $exe"
    src=$sources/${repos[$exe]}
    manifest=$src/${manifests[$exe]}
    [[ -f $src/Cargo.toml ]] || die "missing $src/Cargo.toml"
    jq -e --arg exe "$exe" '.executable == $exe and
        (.operations | type == "object" and length > 0)' "$manifest" >/dev/null ||
        die "expected $exe and its operations in $manifest"
    if ! $dry_run; then
        $studio || [[ -d $weights/$exe ]] || die "missing weights directory: $weights/$exe"
        link=$packages/$exe/weights
        [[ ! -e $link || -L $link ]] || die "refusing to replace $link"
    fi
done

for exe in "${requested[@]}"; do
    src=$sources/${repos[$exe]}
    dest=$packages/$exe
    model=$weights/$exe
    if $studio; then
        case $exe in
            minilm) model=${ARCANA_MODEL_EMBEDDINGS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/arcana/model-embeddings/all-MiniLM-L6-v2} ;;
            trellis-mesh) model=${ARCANA_TRELLIS_MODELS:-$weights/trellis2-gguf-q4} ;;
            triposg-mesh) model=$weights/triposg-2c1c516 ;;
            direct3d-refine) model=${ARCANA_DIRECT3D_DIR:-$weights/direct3d-v3-1.1-int8-512} ;;
            hunyuan3d) model=${ARCANA_HUNYUAN_MODEL_DIR:-$weights/hunyuan3d-2mini-turbo-onnx} ;;
            trellis-texture)
                [[ ! -f $weights/trellis2-gguf-q4/tex_flow_512.gguf ]] || model=$weights/trellis2-gguf-q4
                model=${ARCANA_TRELLIS_MODELS:-$model} ;;
            qwen3-vl)
                [[ ! -d $HOME/models/vision/Qwen3-VL-2B-Instruct ]] || model=$HOME/models/vision/Qwen3-VL-2B-Instruct ;;
        esac
        key=ARCANA_${exe^^}_MODELS
        key=${key//-/_}
        model=$(realpath -ms -- "${!key:-$model}")
    fi
    target=${CARGO_TARGET_DIR:-"$src/target"}
    target=$(realpath -ms -- "$target")
    feature=
    if [[ $exe == ideogram && ( $backend == rocm ||
            ( $backend == auto && -r /dev/kfd && -w /dev/kfd ) ) ]]; then
        feature=rocm
    elif [[ $backend == auto || $backend == vulkan ]]; then
        case $exe in
            triposg-mesh|direct3d-refine|direct3d-v3-texture) feature=vulkan ;;
        esac
    fi
    build=(cargo build --release --locked --bin "$exe" --target-dir "$target")
    if [[ -n $feature ]]; then build+=(--features "$feature"); fi
    echo "$src: ${build[*]} -> $dest (backend=$backend, weights=$model)"
    if $dry_run; then continue; fi
    (
        cd "$src"
        if [[ $feature == rocm ]]; then
            for lib in amdhip64 rocblas; do
                for dir in "${ROCM_PATH:-/opt/rocm}/lib" /usr/lib /nix/store/*/lib; do
                    if [[ -f "$dir/lib$lib.so" ]]; then
                        export RUSTFLAGS="${RUSTFLAGS:-} -Lnative=$dir -Clink-arg=-Wl,-rpath,$dir"
                        break
                    fi
                done
            done
        fi
        "${build[@]}"
    )
    install -Dm755 "$target/release/$exe" "$dest/bin/$exe"
    ln -sfnT -- "$model" "$dest/weights"
    selected=$backend
    if [[ $selected == auto && -n $feature ]]; then selected=$feature; fi
    printf '%s\n' "$selected" > "$dest/backend"
    install -m644 "$src/${manifests[$exe]}" "$dest/mage-package.json"
done
