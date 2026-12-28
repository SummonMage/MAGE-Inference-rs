#!/usr/bin/env bash
# Offline integration test: actual Cargo build without model dependencies.
set -euo pipefail
deploy=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'chmod -R u+w "$tmp"; rm -r -- "$tmp"' EXIT
export MAGE_PACKAGES="$tmp/installed" MAGE_BACKEND=cpu CARGO_NET_OFFLINE=true
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.invalid
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.invalid
mkdir "$tmp/deploy"
cp "$deploy"/{install-packages,refresh-pins}.sh "$tmp/deploy/"
cd "$tmp"
commit() {
    git -C "$1" init -q
    git -C "$1" add .
    git -C "$1" -c commit.gpgsign=false commit -qm fixture
}
mkdir MAGE-Inference-rs
echo pinned > MAGE-Inference-rs/value
commit MAGE-Inference-rs
while read -r exe repo manifest; do
    mkdir -p "$repo"
    printf '{"version":1,"executable":"%s","operations":{"test":{}}}\n' "$exe" \
        > "$repo/${manifest:-mage-package.json}"
    touch "$repo/Cargo.toml" "$repo/Cargo.lock"
    if [[ $exe == minilm ]]; then
        mkdir "$repo/src"
        printf '[package]\nname="minilm"\nversion="1.0.0"\nedition="2021"\n' > "$repo/Cargo.toml"
        printf '[features]\nvulkan=[]\n' >> "$repo/Cargo.toml"
        echo 'fn main(){ print!("{}", include_str!("../../MAGE-Inference-rs/value")); }' > "$repo/src/main.rs"
        cargo generate-lockfile --offline --manifest-path "$repo/Cargo.toml"
    fi
    commit "$repo"
done < <(sed -n "/^done <<'WORKERS'/,/^WORKERS$/{ /^done/d; /^WORKERS/d; p; }" deploy/install-packages.sh)
reject() {
    if "$@" >error.log 2>&1; then echo "unexpected success: $*" >&2; exit 1; fi
    cat error.log
}
deploy/refresh-pins.sh --sources "$tmp"
echo dirty > MAGE-Inference-rs/value
echo broken > MiniLM-rs/src/main.rs
echo broken > MiniLM-rs/mage-package.json
install_fixture() { deploy/install-packages.sh --sources "$tmp" "$@"; }
for backend in auto vulkan; do
    MAGE_BACKEND=$backend install_fixture --studio-cache --dry-run minilm ideogram trellis-mesh >plan
    grep -q -- '--bin minilm --features vulkan' plan
    grep -q -- '--bin ideogram --features vulkan' plan
    grep -q -- '--bin trellis-mesh ->' plan
done
install_fixture --studio-cache --dry-run minilm ideogram >plan
grep -q -- '--bin minilm ->' plan
grep -q -- '--bin ideogram ->' plan
sed '/^minilm /s/ [a-f0-9]\{64\} / 0000000000000000000000000000000000000000000000000000000000000000 /' \
    deploy/packages.lock > bad.lock
reject install_fixture --studio-cache --pins bad.lock minilm
install_fixture --studio-cache minilm
dir=$MAGE_PACKAGES/minilm
[[ $("$dir/bin/minilm") == pinned ]]
reject install_fixture --studio-cache minilm
install_fixture --verify minilm
for file in bin/minilm mage-package.json backend provenance.json; do
    cat "$dir/$file" > orig
    chmod u+w "$dir/$file"
    if [[ $file == provenance.json ]]; then
        jq '.revision = "wrong"' orig > "$dir/$file"
    else
        echo >> "$dir/$file"
    fi
    reject install_fixture --verify minilm
    cat orig > "$dir/$file"
done
install_fixture --verify minilm
