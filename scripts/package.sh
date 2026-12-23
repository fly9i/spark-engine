#!/usr/bin/env bash
# Package a release: dist/spark-engine-<version>-linux-aarch64-cu135-sm121.tar.gz (+ .sha256).
# Contents: pure-Rust + CUDA 13.5 bin/spark-engine (zero PyTorch/LibTorch/exllamav3), serve scripts,
# profiles, runtime env script, Qwen assets, DeepSeek Engram hash export, benchmarks, docs and licenses.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ver=${1:-$(git -C "$root" describe --tags --always 2>/dev/null || echo dev)}
name=spark-engine-$ver-linux-aarch64-cu135-sm121
out=$root/dist/$name
rm -rf "$out"; mkdir -p "$out/bin" "$out/engine-rs" "$out/scripts"
cp "$root/engine-rs/target/release/spark-engine" "$out/bin/"
cp -r "$root/engine-rs/serve" "$root/engine-rs/profiles" "$out/engine-rs/"
find "$out/engine-rs/serve" -name __pycache__ -prune -exec rm -rf {} +
cp "$root/scripts/env.sh" "$root/scripts/fetch_ablit_transplant.py" "$root/scripts/download-models.sh" "$out/scripts/"
cp "$root/scripts/qwen4_assemble_recipe.py" "$root/scripts/qwen4_build_x6.py" "$out/scripts/"
cp "$root/scripts/update-ds41-1214.sh" "$out/scripts/"
cp "$root/scripts/ds41_experts_s2.cpp" "$out/scripts/"
cp -r "$root/assets" "$root/bench" "$root/docs" "$out/"
mkdir -p "$out/reference" && cp -r "$root/reference/ds41" "$out/reference/"
cp "$root/README.md" "$root/README.zh-CN.md" "$root/LICENSE" "$root/THIRD_PARTY.md" "$root/spark.env.example" "$out/"
sed -i "s|^SPARK_BIN=.*|SPARK_BIN=\$SPARK_HOME/bin/spark-engine|" "$out/spark.env.example"
(cd "$root/dist" && tar czf "$name.tar.gz" "$name" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$root/dist/$name.tar.gz"
