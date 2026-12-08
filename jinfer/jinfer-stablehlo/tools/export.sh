#!/usr/bin/env bash
# Exports a GGUF model as StableHLO files (serve.HloExportTool), no backend needed:
#   tools/export.sh MODEL.gguf --out DIR [--prefill 32,128] [--weights raw] [--entries] ...
#   tools/export.sh --help
#   tools/export.sh check PACKAGE MODEL.gguf [--backend xla|iree|interpreter|none] [--steps 16] ...
#     (serve.HloCheckTool: the package against the Java model, teacher-forced greedy tokens)
#   tools/export.sh synthetic PACKAGE [--out FILE.gguf] [--seed 1]
#     (serve.SyntheticGguf: random f32 weights for the package's slots, e.g. a tiny package)
# Compiles the module if needed and runs it on its Maven classpath (every exported port is a
# dependency, so ServiceLoader finds them). The module is outside the reactor: its jinfer / jota
# dependencies come from the local Maven repository. Set JINFER_M2 to build against a private one
# (concurrent builds wipe ~/.m2's com/qxotic; ~/.m2 stays the fallback for third-party artifacts),
# JAVA to pick the JVM, JAVA_OPTS for heap size etc. (default -Xmx8g).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mvn_args=(-q -o -f "$here/pom.xml")
if [[ -n "${JINFER_M2:-}" ]]; then
  mvn_args+=("-Dmaven.repo.local=$JINFER_M2" "-Dmaven.repo.local.tail=$HOME/.m2/repository")
fi
cp_file="$here/target/export.classpath"
if [[ ! -f "$cp_file" || "$here/pom.xml" -nt "$cp_file" ]] \
   || [[ -n "$(find "$here/src/main" -newer "$cp_file" -print -quit)" ]]; then
  mvn "${mvn_args[@]}" compile dependency:build-classpath -Dmdep.outputFile="$cp_file" >&2
fi
main=com.qxotic.jinfer.stablehlo.serve.HloExportTool
case "${1:-}" in
  check) main=com.qxotic.jinfer.stablehlo.serve.HloCheckTool; shift ;;
  synthetic) main=com.qxotic.jinfer.stablehlo.serve.SyntheticGguf; shift ;;
esac
exec "${JAVA:-java}" ${JAVA_OPTS:--Xmx8g} \
  --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -cp "$here/target/classes:$(cat "$cp_file")" \
  "$main" "$@"
