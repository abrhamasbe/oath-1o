#!/usr/bin/env bash
set -euo pipefail

source_dir="${1:-./artifacts}"
destination="${2:-}"
[[ -d "$source_dir" ]] || { echo "Missing artifact directory: $source_dir" >&2; exit 1; }
[[ "$destination" != hf://* ]] || { echo 'Use an rsync endpoint for copy-back with a verifiable remote checksum pass.' >&2; exit 2; }

(
    cd -- "$source_dir"
    pending="$(mktemp ./.oath-sha.XXXXXXXX)"
    trap 'rm -f -- "$pending"' EXIT
    find . -type f ! -path './SHA256SUMS' ! -name '.oath-sha.*' -print0 \
        | sort -z | xargs -0 -r sha256sum > "$pending"
    [[ -s "$pending" ]] || { echo 'Refusing to verify or mirror an empty artifact set.' >&2; exit 1; }
    sha256sum --strict -c "$pending"
    mv -f -- "$pending" SHA256SUMS
)

if [[ -z "$destination" ]]; then
    echo 'Local checksums verified; off-node transfer was not requested.'
    exit 0
fi

rsync -a --checksum --secluded-args --exclude='.oath-sha.*' -- "${source_dir%/}/" "${destination%/}/"
changes="$(rsync -rcni --secluded-args --exclude='.oath-sha.*' -- "${source_dir%/}/" "${destination%/}/")"
if [[ -n "$changes" ]]; then
    printf 'Destination verification failed:\n%s\n' "$changes" >&2
    exit 1
fi

echo 'Destination content matched source checksums. Billing is not controlled by this script.'
