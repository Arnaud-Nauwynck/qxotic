#!/usr/bin/env bash
# Python with the pinned IREE compiler and runtime wheels, for run_package.py --backend iree:
#   tools/iree-python.sh tools/run_package.py PACKAGE MODEL.gguf --backend iree --feed 9707,11
#   mvn test -Dtest=HloPackagePythonTest -Dstablehlo.iree.python=tools/iree-python.sh
# The version matches the iree-base-compiler whose libIREECompiler.so the Java IREE backend loads
# (JOTA_IREE_COMPILER_LIB), so a package's iree/<key>.vmfb is shared by both.
# First use creates the venv with uv (override its location with JINFER_IREE_ENV); later uses just run it.
set -euo pipefail
IREE_VERSION=3.14.0
env="${JINFER_IREE_ENV:-$HOME/.local/share/jinfer-stablehlo/iree-$IREE_VERSION}"
if [[ ! -x "$env/bin/python" ]]; then
  command -v uv >/dev/null || { echo "iree-python.sh: needs uv (https://docs.astral.sh/uv/)" >&2; exit 1; }
  uv venv -q "$env" >&2
  VIRTUAL_ENV="$env" uv pip install -q numpy ml_dtypes \
    "iree-base-compiler==$IREE_VERSION" "iree-base-runtime==$IREE_VERSION" >&2
fi
# IREE's local runtime mallocs its transient buffers (the dequantized weights of raw packages,
# ~30 GB per call for a 4B model) and glibc mmaps / munmaps each one: ~7M page faults and ~20 s of
# system time per call. Keep freed memory in the heap instead (RSS stays at its peak).
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=68719476736}"
exec "$env/bin/python" "$@"
