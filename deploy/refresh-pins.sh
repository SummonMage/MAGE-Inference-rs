#!/usr/bin/env bash
# Regenerate a complete candidate from committed sibling HEADs, never worktrees.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if (( $# != 0 )) && [[ $# != 2 || $1 != --sources || ! -d $2 ]]; then
    echo "Usage: $0 [--sources DIR]" >&2
    exit 2
fi
candidate=$(mktemp "$here/packages.lock.XXXXXXXX")
trap 'rm -f -- "$candidate"' EXIT
bash "$here/install-packages.sh" --print-pins "$@" > "$candidate"
bash "$here/install-packages.sh" --pins "$candidate" --dry-run --studio-cache "$@" >/dev/null
chmod 644 "$candidate"
mv -T "$candidate" "$here/packages.lock"
