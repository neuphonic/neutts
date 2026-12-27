#!/bin/bash
# Puts the exact eSpeak NG source (and the sonic source its CMake fetches) into src/, without git history.
# Run once before building the sdist or a wheel from this folder.
set -euo pipefail
cd "$(dirname "$0")"
ESPEAK_NG=69bfd1efde0236654ccc117a28d04aef27673a30
SONIC=fbf75c3d6d846bad3bb3d456cbc5d07d9fd8c104
get() {
    local url=$1 commit=$2 dest=$3 tmp
    [ -e "$dest" ] && { echo "$dest exists"; return; }
    tmp=$(mktemp -d)
    git -c advice.detachedHead=false clone -q "$url" "$tmp/repo"
    git -C "$tmp/repo" checkout -q "$commit"
    test "$(git -C "$tmp/repo" rev-parse HEAD)" = "$commit"
    mkdir -p "$dest"
    git -C "$tmp/repo" archive --format=tar HEAD | tar -x -C "$dest"
    echo "$commit" > "$dest/COMMIT"
}
get https://github.com/espeak-ng/espeak-ng.git "$ESPEAK_NG" src/espeak-ng
get https://github.com/waywardgeek/sonic.git "$SONIC" src/sonic
