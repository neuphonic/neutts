#!/usr/bin/env bash
# get_models.sh - download NeuTTS Mini 1's model files into a folder, with your own Hugging Face account.
#
#   scripts/get_models.sh [--cpu-only] [--japanese] [--cloning] [--repo neuphonic/neutts-mini-1] [--revision main] <folder>
#
# Accept the terms on the model's page first (https://huggingface.co/neuphonic/neutts-mini-1). The token is HF_TOKEN, else
# the one `hf auth login` saved, else you are asked for it (and it is not saved). It is for this computer only: an app
# must never contain it. Give the app the folder instead, or a copy of its files on your own server.
#
# --cpu-only leaves out the Neural Engine's models, which only iPhones and Macs use. --japanese adds the dictionary
# (107 MB), which only Japanese text needs. --cloning adds the voice encoder (50 MB), which only making a new voice needs
# (neutts_voice_create). Every file is checked against the repo's SHA256SUMS. Files that are already there and right are
# kept, so run it again to continue or to update. The files are the ones this version was released with: --revision names
# another branch, tag or commit of the repo, such as main for the newest.
set -euo pipefail

REPO=neuphonic/neutts-mini-1
# The commit of neuphonic/neutts-mini-1 that this release downloads; any other repo downloads its main branch.
RELEASE=0d00c58515ae2063ef41a9781a64005a0bab6ed0
REVISION=""
CPU_ONLY=0
CLONING=0
JAPANESE=0
ENCODER=neutts-voice-encoder-q8_0.gguf
DIR=""
die() { printf 'get_models.sh: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --cpu-only) CPU_ONLY=1; shift ;;
        --cloning) CLONING=1; shift ;;
        --japanese) JAPANESE=1; shift ;;
        --repo) [[ $# -ge 2 ]] || die "--repo needs a name"; REPO="$2"; shift 2 ;;
        --revision) [[ $# -ge 2 ]] || die "--revision needs a branch, tag or commit"; REVISION="$2"; shift 2 ;;
        -h | --help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) die "unknown option: $1" ;;
        *) [[ -z "$DIR" ]] || die "one folder only"; DIR="$1"; shift ;;
    esac
done
[[ -n "$DIR" ]] || die "say which folder to put the files in, for example: scripts/get_models.sh MyApp/Models"
HUB="${HF_ENDPOINT:-https://huggingface.co}"
PAGE="https://huggingface.co/$REPO"
if [[ -z "$REVISION" ]]; then [[ "$REPO" == neuphonic/neutts-mini-1 ]] && REVISION="$RELEASE" || REVISION=main; fi

TOKEN="${HF_TOKEN:-}"
saved="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
if [[ -z "$TOKEN" && -s "$saved" ]]; then TOKEN="$(tr -d '[:space:]' < "$saved")"; fi

sha256() { if command -v shasum > /dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -c1-64; }

get() {   # get <path in the repo> <file>: prints the HTTP status. The token goes to curl outside its command line.
    local show=(-sS)
    [[ ! -t 2 || "$1" != *.gguf && "$1" != */weight.bin && "$1" != */sys.dic ]] || show=(-#)
    if [[ -n "$TOKEN" ]]; then
        curl "${show[@]}" -L -o "$2" -w '%{http_code}' -H @<(printf 'Authorization: Bearer %s\n' "$TOKEN") "$HUB/$REPO/resolve/$REVISION/$1"
    else
        curl "${show[@]}" -L -o "$2" -w '%{http_code}' "$HUB/$REPO/resolve/$REVISION/$1"
    fi
}

mkdir -p "$DIR"
part="$DIR/.download.part"
trap 'rm -f "$part"' EXIT

while :; do
    status="$(get SHA256SUMS "$part")" || die "can't reach $HUB"
    case "$status" in
        200) break ;;
        401)
            [[ -z "$TOKEN" ]] || echo "Hugging Face doesn't know this token." >&2
            [[ -t 0 && -t 2 ]] || die "$REPO needs your Hugging Face account: accept the terms at $PAGE, then run 'hf auth login' or set HF_TOKEN"
            printf '%s needs your Hugging Face account:\n  1. Accept the terms: %s\n  2. Create a token with read access: https://huggingface.co/settings/tokens\n' "$REPO" "$PAGE" >&2
            read -r -s -p "Paste the token (it stays hidden): " TOKEN < /dev/tty || TOKEN=""
            echo >&2
            [[ -n "$TOKEN" ]] || die "no token" ;;
        403) die "this token can't open $REPO: accept the terms at $PAGE with the same account" ;;
        *) die "$REPO: no SHA256SUMS (HTTP $status)" ;;
    esac
done
sums="$(cat "$part")"
[[ "$CLONING" == 0 || "$sums" == *"$ENCODER"* ]] || die "$REPO has no $ENCODER"
[[ "$JAPANESE" == 0 || "$sums" == *" japanese/sys.dic"* || "$sums" == *"*japanese/sys.dic"* ]] ||
    die "$REPO has no Japanese dictionary (japanese/sys.dic)"

kept=0 got=0 list=""
while read -r want path; do
    path="${path#\*}"; path="${path#./}"
    [[ "$want" =~ ^[0-9a-f]{64}$ && -n "$path" && "$path" != /* && "/$path/" != */../* ]] || die "SHA256SUMS has a line that isn't a file: $path"
    [[ "$path" == *.gguf || "$path" == *.mlmodelc/* || "$path" == japanese/* || "$path" == config.json ]] || continue   # config.json: what Hugging Face counts downloads by
    [[ "$CPU_ONLY" == 0 || "$path" != *.mlmodelc/* ]] || continue
    [[ "$CLONING" == 1 || "$path" != "$ENCODER" ]] || continue
    [[ "$JAPANESE" == 1 || "$path" != japanese/* ]] || continue
    list+="$want  $path"$'\n'
    if [[ -f "$DIR/$path" && "$(sha256 "$DIR/$path")" == "$want" ]]; then kept=$((kept + 1)); continue; fi
    [[ "$path" != *.gguf && "$path" != */weight.bin && "$path" != */sys.dic ]] || echo "$path" >&2
    status="$(get "$path" "$part" < /dev/null)" || die "$path: the download stopped; run this again to continue"
    [[ "$status" == 200 ]] || die "$path: HTTP $status"
    [[ "$(sha256 "$part")" == "$want" ]] || die "$path: the download is damaged; run this again"
    mkdir -p "$(dirname "$DIR/$path")"
    mv "$part" "$DIR/$path"
    got=$((got + 1))
done <<< "$sums"
((kept + got > 0)) || die "$REPO has no model files"
printf '%s' "$list" > "$DIR/SHA256SUMS"   # for a copy on your own server: swift/README.md
echo "$DIR: $got files downloaded, $kept already there" >&2
