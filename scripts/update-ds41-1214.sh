#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run from an existing v0.3.28 installation. No weights, service restart or binary download.
set -euo pipefail
root=$(cd "${1:-.}" && pwd)
cd "$root"
files=(engine-rs/serve/{ds41_server.py,ds41-rank.sh,start-ds41.sh} scripts/download-models.sh bench/ds41_prompt_test.py)
for path in "${files[@]:0:4}" engine-rs/serve/openai_server.py; do
  [[ -f "$path" ]] || { echo "Missing $root/$path. Specify the spark-engine v0.3.28 directory." >&2; exit 1; }
done
base=https://raw.githubusercontent.com/fly9i/spark-engine/v0.3.29
stage=$(mktemp -d "$root/.ds41-update.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for path in "${files[@]}"; do
  mkdir -p "$stage/$(dirname "$path")"
  curl --retry 3 -fsSL "$base/$path" -o "$stage/$path"
done
(
  cd "$stage"
  sha256sum --check <<'HASHES'
6c4b0d7c5a12cdd03a65c26d0030fa7b3412d166d64447967f03e12e56bdb37d  engine-rs/serve/ds41_server.py
2574b71a1478bbd9f3bab378fdcb904a22811826c085288537653c9e54493f88  engine-rs/serve/ds41-rank.sh
e63b3438a64027d0b32bf9958289d0bcdcae6dc9820ccb21fca1ecc21f0150ea  engine-rs/serve/start-ds41.sh
666a0101c65774eab96d8acfa0e2de8c3f8b642789991c8bbe706e804013a908  scripts/download-models.sh
58697301cf7d32b49021311964b893a502d83da449cd79c6ab55caaf948c69ce  bench/ds41_prompt_test.py
HASHES
  for script in engine-rs/serve/*.sh scripts/*.sh; do bash -n "$script"; done
  python3 -m py_compile engine-rs/serve/ds41_server.py bench/ds41_prompt_test.py
)
backup=
for path in "${files[@]}"; do
  if cmp -s "$stage/$path" "$path"; then continue; fi
  if [[ -z "$backup" ]]; then
    backup=$(mktemp -d "$root/backup-ds41.XXXXXX")
    echo "Backup: $backup"
    for original in "${files[@]}"; do
      if [[ -e "$original" ]]; then cp -a --parents "$original" "$backup/"; fi
    done
  fi
  mkdir -p "$(dirname "$path")"
  if [[ "$path" == *.sh ]]; then chmod 755 "$stage/$path"; else chmod 644 "$stage/$path"; fi
  mv -fT "$stage/$path" "$path"
done
echo "DS41 v0.3.29 scripts ready. Binary, spark.env, weights and running services unchanged."
echo "Next: https://github.com/fly9i/spark-engine/blob/v0.3.29/docs/ds41-1214.md"
