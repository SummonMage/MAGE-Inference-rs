#!/usr/bin/env bash
# Build only the Git objects selected by the trusted release lock.
set -euo pipefail
export GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1

die() { echo "install-packages: $*" >&2; exit 2; }
usage() {
    echo "Usage: $0 (--weights DIR | --studio-cache | --verify) [--sources DIR] [--pins FILE] [--dry-run] [executable ...]"
}

deploy=$(cd "$(dirname "$0")" && pwd)
sources=$(cd "$deploy/../.." && pwd)
pins=$deploy/packages.lock
packages=$(realpath -ms -- "${MAGE_PACKAGES:-"$HOME/.local/share/mage-inference/packages"}")
backend=${MAGE_BACKEND:-auto}
weights=
studio=false
dry_run=false
mode=install
requested=()
while (($#)); do
    case $1 in
        --weights) weights=${2:?missing weights directory}; shift ;;
        --studio-cache) studio=true ;;
        --sources) sources=${2:?missing sources directory}; shift ;;
        --pins) pins=${2:?missing pin file}; shift ;;
        --verify) mode=verify ;;
        --print-pins) mode=refresh ;;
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
if [[ $mode == install ]]; then
    [[ -n $weights ]] || die "supply --weights DIR or --studio-cache"
    weights=$(realpath -ms -- "$weights")
else
    [[ -z $weights && $dry_run == false ]] || die "unexpected installation flags"
fi
case $backend in auto|cpu|rocm|vulkan) ;; *) die "invalid MAGE_BACKEND: $backend" ;; esac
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
digest() { sha256sum | cut -d' ' -f1; }
check_manifest() {
    jq -es --arg exe "$1" 'length == 1 and (.[0] | .version == 1 and .executable == $exe and
        (.operations | type == "object" and length > 0))' >/dev/null ||
        die "invalid manifest for $1"
}
declare -A revisions manifest_hashes lock_hashes
engine=MAGE-Inference-rs
if [[ $mode == refresh ]]; then
    ((${#requested[@]} == 0)) || die "refresh the full catalogue together"
    echo "# repository commit (engine); executable repository commit manifest_sha256 cargo_lock_sha256 (workers)"
    engine_revision=$(git -C "$sources/$engine" rev-parse --verify HEAD)
    echo "$engine $engine_revision"
    for exe in "${all[@]}"; do
        repo=${repos[$exe]}
        src=$sources/$repo
        if [[ ! -v revisions[$repo] ]]; then
            revision=$(git -C "$src" rev-parse --verify HEAD)
            revisions[$repo]=$revision
        fi
        revision=${revisions[$repo]}
        object=$revision:${manifests[$exe]}
        git -C "$src" show "$object" | check_manifest "$exe"
        manifest_hash=$(git -C "$src" show "$object" | digest)
        lock_hash=$(git -C "$src" show "$revision:Cargo.lock" | digest)
        echo "$exe $repo $revision $manifest_hash $lock_hash"
    done
    exit
fi

engine_revision=
while read -r exe repo revision manifest_hash lock_hash extra; do
    [[ -n $exe && $exe != \#* ]] || continue
    if [[ $exe == "$engine" ]]; then
        [[ -z $engine_revision && -z $revision && $repo =~ ^[a-f0-9]{40}$ ]] || die "bad engine pin"
        engine_revision=$repo
        continue
    fi
    [[ $exe =~ ^[a-z0-9-]+$ && ${repos[$exe]:-} == "$repo" && -n $repo &&
       ! -v manifest_hashes[$exe] && $revision =~ ^[a-f0-9]{40}$ &&
       $manifest_hash =~ ^[a-f0-9]{64}$ && $lock_hash =~ ^[a-f0-9]{64}$ && -z $extra &&
       ${revisions[$repo]:-$revision} == "$revision" ]] || die "invalid or duplicate pin: $exe"
    revisions[$repo]=$revision
    manifest_hashes[$exe]=$manifest_hash
    lock_hashes[$exe]=$lock_hash
done < "$pins"
[[ -n $engine_revision && ${#manifest_hashes[@]} == ${#all[@]} ]] || die "incomplete $pins"
if ((${#requested[@]} == 0)); then requested=("${all[@]}"); fi

check_digest() {
    [[ $(digest) == "$1" ]] || die "SHA-256 mismatch: $2"
}

verify() {
    local dir=$1
    [[ -x $dir/bin/$exe && -f $dir/bin/$exe && -L $dir/weights ]] || die "incomplete package: $exe"
    check_manifest "$exe" < "$dir/mage-package.json"
    check_digest "${manifest_hashes[$exe]}" "$exe manifest" < "$dir/mage-package.json"
    jq -es --arg exe "$exe" --arg repo "$repo" --arg revision "$revision" \
        --arg engine "$engine_revision" --arg manifest "${manifest_hashes[$exe]}" \
        --arg lock "${lock_hashes[$exe]}" --arg binary "$(digest < "$dir/bin/$exe")" \
        --arg backend "$(digest < "$dir/backend")" --rawfile policy "$dir/backend" '
        length == 1 and (.[0] | .version == 1 and .executable == $exe and .repository == $repo
        and .revision == $revision and .engine_revision == $engine and .manifest_sha256 == $manifest
        and .cargo_lock_sha256 == $lock and .binary_sha256 == $binary and .backend_sha256 == $backend
        and (.backend + "\n") == $policy)' "$dir/provenance.json" >/dev/null ||
        die "provenance or digest mismatch: $exe"
}

# Check the entire selection before starting any builds.
declare -A seen
for exe in "${requested[@]}"; do
    [[ $exe =~ ^[a-z0-9-]+$ && -v repos[$exe] && ! -v seen[$exe] ]] || die "unknown or duplicate executable: $exe"
    seen[$exe]=1
    repo=${repos[$exe]}
    revision=${revisions[$repo]}
    if [[ $mode == verify ]]; then
        verify "$packages/$exe"
        echo "$exe: verified $revision"
        continue
    fi
    src=$sources/$repo
    object=$revision:${manifests[$exe]}
    [[ $(git -C "$src" cat-file -t "$revision") == commit ]] || die "missing commit: $repo@$revision"
    git -C "$src" cat-file -e "$revision:Cargo.toml"
    git -C "$src" show "$object" | check_manifest "$exe"
    git -C "$src" show "$object" | check_digest "${manifest_hashes[$exe]}" "$exe manifest"
    git -C "$src" show "$revision:Cargo.lock" | check_digest "${lock_hashes[$exe]}" "$exe Cargo.lock"
    if ! $dry_run; then
        $studio || [[ -d $weights/$exe ]] || die "missing weights directory: $weights/$exe"
        [[ ! -e $packages/$exe && ! -L $packages/$exe ]] || die "immutable package exists: $packages/$exe; use a fresh MAGE_PACKAGES"
    fi
done
if [[ $mode == verify ]]; then exit 0; fi
[[ $(git -C "$sources/$engine" cat-file -t "$engine_revision") == commit ]] || die "missing engine commit: $engine_revision"
extract() {
    mkdir "$scratch/$1"
    git -C "$sources/$1" archive --format=tar "$2" | tar -xf - -C "$scratch/$1"
}
if ! $dry_run; then
    mkdir -p "$packages"
    scratch=$(mktemp -d "$packages/.build.XXXXXXXX")
    stage=
    cleanup() {
        if [[ -n $stage && -d $stage ]]; then
            chmod u+w "$stage" "$stage/bin" || :
            rm -r -- "$stage"
        fi
        rm -r -- "$scratch"
    }
    trap cleanup EXIT
    extract "$engine" "$engine_revision"
fi

for exe in "${requested[@]}"; do
    repo=${repos[$exe]}
    revision=${revisions[$repo]}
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
    feature=
    if [[ $exe == ideogram && ( $backend == rocm ||
            ( $backend == auto && -r /dev/kfd && -w /dev/kfd ) ) ]]; then
        feature=rocm
    elif [[ $backend == auto || $backend == vulkan ]]; then
        case $exe in
            triposg-mesh|partcrafter|direct3d-s2|direct3d-refine|direct3d-v3-texture) feature=vulkan ;;
        esac
    fi
    build=(cargo build --release --locked --offline --bin "$exe")
    if [[ -n $feature ]]; then build+=(--features "$feature"); fi
    echo "$repo@$revision (MAGE@$engine_revision): ${build[*]} -> $dest (backend=$backend, weights=$model)"
    if $dry_run; then continue; fi
    src=$scratch/$repo
    if [[ ! -d $src ]]; then extract "$repo" "$revision"; fi
    check_digest "${lock_hashes[$exe]}" "$exe Cargo.lock" < "$src/Cargo.lock"
    target=$scratch/target-$repo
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
        "${build[@]}" --target-dir "$target"
    )
    stage=$(mktemp -d "$packages/.stage.XXXXXXXX")
    install -Dm755 "$target/release/$exe" "$stage/bin/$exe"
    ln -s -- "$model" "$stage/weights"
    selected=$backend
    if [[ $selected == auto && -n $feature ]]; then selected=$feature; fi
    printf '%s\n' "$selected" > "$stage/backend"
    install -m644 "$src/${manifests[$exe]}" "$stage/mage-package.json"
    jq -n --arg exe "$exe" --arg repo "$repo" --arg revision "$revision" \
        --arg engine "$engine_revision" --arg manifest "${manifest_hashes[$exe]}" \
        --arg lock "${lock_hashes[$exe]}" --arg binary "$(digest < "$stage/bin/$exe")" \
        --arg backend "$(digest < "$stage/backend")" --arg policy "$selected" --arg feature "$feature" \
        '{version:1, executable:$exe, repository:$repo, revision:$revision, engine_revision:$engine,
          manifest_sha256:$manifest, cargo_lock_sha256:$lock, binary_sha256:$binary,
          backend_sha256:$backend, backend:$policy, features:[$feature | select(length>0)]}' \
        > "$stage/provenance.json"
    verify "$stage"
    chmod 555 "$stage" "$stage/bin" "$stage/bin/$exe"
    chmod 444 "$stage"/{backend,mage-package.json,provenance.json}
    mv -nT "$stage" "$dest"
    [[ ! -d $stage ]] || die "package appeared during build: $dest"
    stage=
done
