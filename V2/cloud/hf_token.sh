#!/usr/bin/env bash
# Hugging Face token on a rented node: stored once via a hidden prompt, loaded into HF_TOKEN only when needed.
#   bash V2/cloud/hf_token.sh store      # hidden prompt -> $HF_TOKEN_FILE (default /root/.secrets/hf_token, 700/600)
#   source V2/cloud/hf_token.sh load     # exports HF_TOKEN in the current shell from that file (prints nothing)
# Use a READ-ONLY token. Never print, log or commit it. .secrets/ is gitignored and excluded from push.sh.
# The token is never on a command line (printf/read are bash builtins), so it isn't in shell history or `ps`.
# Default is the pod's LOCAL disk: RunPod's /workspace network volume ignores chmod (files show 666, dirs 777), so a
# token there is not permission-protected. Local disk is wiped on pod stop: re-store after a restart.
_hf_file="${HF_TOKEN_FILE:-/root/.secrets/hf_token}"
case "${1:-}" in
  store)
    set +x
    umask 077; mkdir -p "$(dirname "$_hf_file")"; chmod 700 "$(dirname "$_hf_file")"
    IFS= read -rs -p "HF read-only token (hidden): " _t; echo
    [[ -n "$_t" ]] || { echo "empty; nothing stored" >&2; exit 1; }
    printf '%s' "$_t" > "$_hf_file"; chmod 600 "$_hf_file"; unset _t
    echo "stored at $_hf_file (600)";;
  load)
    { set +x; } 2>/dev/null
    if [[ -r "$_hf_file" ]]; then IFS= read -r HF_TOKEN < "$_hf_file"; export HF_TOKEN
    else echo "no token file at $_hf_file; run: bash V2/cloud/hf_token.sh store" >&2; fi;;
  *) echo "usage: hf_token.sh store | source hf_token.sh load" >&2;;
esac
