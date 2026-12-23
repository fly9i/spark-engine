#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Run from an existing v0.3.28 or v0.3.29 installation. No weights, service restart or binary download.
set -euo pipefail
root=$(cd "${1:-.}" && pwd)
cd "$root"
files=(engine-rs/serve/{ds41_server.py,ds41-rank.sh,start-ds41.sh} scripts/download-models.sh bench/ds41_prompt_test.py)
for path in "${files[@]:0:4}" engine-rs/serve/openai_server.py; do
  [[ -f "$path" ]] || { echo "Missing $root/$path. Specify the spark-engine v0.3.28 or v0.3.29 directory." >&2; exit 1; }
done
base=https://raw.githubusercontent.com/fly9i/spark-engine/09571cf913b521c3a99218a136897874f2494faf
stage=$(mktemp -d "$root/.ds41-update.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for path in "${files[@]}"; do
  mkdir -p "$stage/$(dirname "$path")"
  curl --retry 3 -fsSL "$base/$path" -o "$stage/$path"
done
(
  cd "$stage"
  sha256sum --check <<'HASHES'
af5bd255f9754cb80e336e8c613d8de5deeda136dc77fcedcbe20c198ebe5201  engine-rs/serve/ds41_server.py
2574b71a1478bbd9f3bab378fdcb904a22811826c085288537653c9e54493f88  engine-rs/serve/ds41-rank.sh
e63b3438a64027d0b32bf9958289d0bcdcae6dc9820ccb21fca1ecc21f0150ea  engine-rs/serve/start-ds41.sh
666a0101c65774eab96d8acfa0e2de8c3f8b642789991c8bbe706e804013a908  scripts/download-models.sh
348f7615242c7a6460231f29672f857e182d2750082ae3529020bd2ebf5ad82e  bench/ds41_prompt_test.py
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
echo "DS41 1214 scripts ready (max effort 256K). Binary, spark.env, weights and running services unchanged."
echo "Next: https://github.com/fly9i/spark-engine/blob/main/docs/ds41-1214.md"
