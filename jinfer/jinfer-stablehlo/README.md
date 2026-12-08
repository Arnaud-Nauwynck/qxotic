# jinfer-stablehlo (experimental)

Exports jinfer language models as [StableHLO](https://github.com/openxla/stablehlo) programs with
`jota-stablehlo`, checks them against the Java models, and (later) runs them on StableHLO backends
(the `jota-stablehlo` interpreter, XLA through PJRT, IREE).

Standalone module: it is **not** listed in `jinfer/pom.xml`, and it changes no existing code.

```bash
# once, if jota-stablehlo is not in the local repository yet
mvn -f jota/pom.xml install -pl jota-stablehlo -am -DskipTests
# build and test this module
mvn -f jinfer/jinfer-stablehlo/pom.xml verify
```

## Packages

| package | contents |
|---|---|
| `build` | `HloModule`, `HloFunction`, `HloBuilder`: typed StableHLO construction (element-wise, shapes, `dot_general`, `reduce`, `gather`, top-k, `while`, `func.call`, argument aliasing) with eager shape checks |
| `nn` | LLM blocks, one per `jinfer-kernels` family: `Norm`, `Linear`, `Rope`, `Ffn`, `Attention`, `DeltaNet` |
| `program` | `ProgramManifest` (weight / state arguments, entry functions: `decode` / `prefill_T`, and for speculative decoding `score_T` (logits of every row) and `draft_D`), `ExportedModel` (program + manifest, `write` as text and portable artifact) |
| `serve` | `HloLanguageModel` (a jinfer `LanguageModel` on a runner; `SpeculativeDecoding` when the program has draft and score entries: Qwen3.5 with its MTP layer, `jinfer.hlo.draft=D`), `HloModelProvider`, `HloPackages` |
| `models.qwen35` | `Qwen35HloExporter`: Qwen3.5 text model (dense FFN, gated full attention, Gated DeltaNet), one `@forward_<T>` per batch size |

## Tests

- `HloBuilderTest`: every builder op verifies (`Verifier`), round-trips through pretty text,
  generic text and portable artifacts (1.0.0 and current), and is interpreted to known values.
- `NnParityTest`: each `nn` block against the kernel it mirrors on random inputs
  (`Norms.rmsnormRows`, `MatMul.gemm`, `RoPE.fill` + `applyNeox` / `applyInterleaved` with plain,
  partial and YaRN schedules, SwiGLU, `FlashAttention.causalPrefill` with the f16 KV cache over
  prefill + prefill + decode, sliding window against the definition).
- `Qwen35HloParityTest`: a tiny random Qwen3.5 (2 Gated DeltaNet + 2 full-attention layers) run by
  the Java model and by its export on the interpreter from the same weights; logits and every state
  tensor agree after a 5-token prefill and two steps (logits max abs err ≤ 1.5e-4). It sits in the
  model's package, in test sources only, to reach `Qwen35`'s package-private constructor and state.

## Exporting a model to StableHLO files

`tools/export.sh` (`serve.HloExportTool`) loads a GGUF with its jinfer port and writes its program,
no backend involved:

```bash
export JINFER_M2=/path/to/private/m2     # optional: build against a private Maven repository
export JINFER_JAM=native                 # optional: jam kernels for the Java model (faster prefill; not for checks, below)
jinfer/jinfer-stablehlo/tools/export.sh model.gguf --out exports \
    [--context 4096] [--prefill 32,128] [--weights f32|bf16|raw] [--draft 3] [--media 64,256] \
    [--entries] [--mmproj mmproj.gguf --vision 256,1024 [--vision-weights f16]] [--name N] [--force]
```

It writes `exports/<gguf>.ctx<C>.p<T>.<weights>[.d<D>][.m<N>]/` (named after what was exported: a
`--draft` or `--media` the model ignores is left out, with a warning). The directory holds:

- `manifest.json`, `program.vhlo.bc` and `program.mlir`: a `ProgramPackage`, the same package (same
  key) that the provider's cache holds for these settings. `run_package.py` and `HloPackages.open`
  read it;
- `export.json`: the command's settings, the GGUF, timings, the operation count per entry, and the
  GGUF tensors the program does not take as arguments (a small one may be baked in as constants);
- with `--entries`, `entries/<function>.mlir` / `.vhlo.bc`: each entry alone as `@main`, for
  compilers that take one function (PJRT, `iree-compile`).

With `--mmproj`, `<name>.vision/` holds the vision tower's package. Its weights are the mmproj's
tensors by name, 4-D patch kernels included. The tower is exported for `qwen3vl_merger`, `gemma4v`
and `gemma4uv`.

Settings mean what the `jinfer.hlo.*` properties mean to `HloModelProvider`. With `--weights raw`
the package is tied to the GGUF's quantization types.

Memory on XLA CPU: the program decodes each matrix weight just before the layer that uses it
(`program.WeightValues`, ordered by `optimization_barrier`), so only about one layer's weights are
in f32 at a time. A PJRT CPU plugin built from current openxla/xla (PJRT 0.119) keeps that order.
The pip `xla-cpu-pjrt` 0.0.1 wheel (`jota-backend-xla/tools/fetch-cpu-plugin.sh`) does not: it
decodes everything up front, about 4 bytes per parameter (a 27B needs more than 125 GB). For large
raw packages, set `JOTA_XLA_PLUGIN` to a locally built `pjrt_c_api_cpu_plugin.so`. An exporter
must go through `WeightValues.linear` for that order (`TinyExportsTest` checks every program).
MoE decode steps gather the selected experts in their stored (quantized) form and decode only those
(`WeightValues.experts`, `Moe.Experts`). An entry of `T` rows uses this gather form while
`T·K ≤ E/2` (`Moe.Impl.AUTO`), else the dense form, which decodes the whole stack once and runs every
expert on every row; its dots take the weights as left operand (with the weights on the right, XLA CPU
transposes every decoded stack, 5–6× slower).
Buckets for MoE models (the default stays `--prefill 32`, the provider's): add a big bucket where
`prefill_32` is dense (`2·32·K > E`: gpt-oss, Mellum, LFM2-8B-A1B), e.g. `--prefill 32,256`: 256
prompt tokens in 36 s instead of 90 s on gpt-oss, short prompts unchanged since the runner takes the
smallest entry that holds them; add a small one where `prefill_8` is still the gather (`2·8·K ≤ E`:
Qwen3.5 MoE, Maple, Nemotron), e.g. `--prefill 8,32`: a short prompt 15 s faster on Qwen3.5-35B.
Each bucket is one more entry to compile.

Timings separate the one-time compile: `check` prints `opened in X s (compile C s)` (or `compile
cached, read in C s`), `run_package.py` prints the run and the compile apart, and the provider logs
the runner's compile with the open time (`HloRunner.compileSeconds`).

`tools/export.sh check PACKAGE model.gguf [--backend xla|iree|interpreter|none] [--steps 16]
[--media N [--mmproj mmproj.gguf]] [--write DIR] [--python-logits FILE] [--speculate D]` (`serve.HloCheckTool`) checks a package against the Java
model:

- the Java model is teacher-forced on its own greedy tokens, and the package (on the backend, GGUF
  weights, no model code) reads the same batches;
- per batch it prints both top-1 tokens and the max |Δlogit|;
- `--write` saves the batches as `run_package.py --feed` arguments, with the Java logits, so that a
  Python run can be compared with `--python-logits`;
- `--media N` puts N seeded random rows after the prompt, as one bidirectional embeddings block on
  both sides, so the package's `embed_N` entries are checked too. LFM2 and Gemma 4 refuse embedding
  rows when no mmproj is loaded: add `--mmproj mmproj.gguf` to load the Java model with its tower
  (not run: the rows are given). Without it, Gemma 4 gets a stand-in tower that is never called;
- `--prompt-ids I,J,...` gives token ids instead of `--prompt` text;
- `JINFER_JAM=native|vector` speeds up the Java prefill (LFM3-1.7B, 1576 tokens: 78 → 10 s) but the
  jam kernels quantize the activations to int8 (`jam/PRECISION.md`, ~0.4–1% per dot): on a long
  prompt the Java logits move by 0.5–2.4 (LFM3: 0.76 with jam, 0.0106 without, against the
  package). Leave it unset when the numbers matter;
- `--java-chunk N` feeds the prompt to the Java model in chunks of `N` rows. The default is the
  package's largest prefill entry, the chunks the package reads; `--java-chunk 0` reads the prompt
  in one Java batch. The Java model attends its current batch's K/V in f32 and earlier positions from
  the f16 cache, so a 1564-token prompt in one Java batch differs from the package's 32-row chunks
  by up to ~1.5 in the logits (Mellum, Gemma 4), while chunked Java and the package agree;
- `--speculate D`, for a package exported with `--draft`: after the batches, `steps` tokens of
  greedy speculative decoding through the package's `draft_D` / `score_T` entries, and through the
  Java model's own loop when it has a draft head (both via `SpeculativeDecoding`). It fails when the
  package emits a token that is not its own greedy token (the audit tap), or accepts no draft while
  the Java model accepts some (a wrong draft head). Agreement with the Java plain greedy tokens and
  with the Java speculative tokens is printed, but does not decide the exit status: verify rows are
  one batch, so a near tie can flip.

`tools/export.sh check NAME.vision model.gguf --mmproj mmproj.gguf [--image FILE|WxH]...
[--tolerance T]` checks a vision package instead:

- each image (a file, or `WxH` for a synthetic one; default `112x112`, `160x96`, `448x320`) is
  encoded by the port's Java tower and by the package's `vision_N` entries (mmproj tensors, host
  preprocessing of `HloQwen35Vision` / `HloGemma4Vision`);
- it prints the max |Δ| of each image against its largest |value|, and whether the package key
  matches this mmproj exported by the current code (then the weight type is known). The key
  hashes the module's classes, so it differs after any rebuild: the weight type then comes from
  the package's `export.json` (`visionWeights`);
- the default tolerance is 2e-3 relative for f32 weights, 2e-2 otherwise. An image the Java tower
  refuses is skipped; one larger than the largest entry fails.

`TinyExportsTest` (opt-in, `-Dstablehlo.exportDir=DIR`) writes every exporter's program for its
parity test's tiny configurations (`DIR/tiny-<arch>-<variant>/`, plus `tiny-sha256.txt`).
Its always-on test compares the same hashes with the committed
`src/test/resources/com/qxotic/jinfer/stablehlo/serve/tiny-sha256.txt`, so a change to an exporter
or to the block library shows, package by package. After an intended change, run
`mvn test -Dtest=TinyExportsTest -Dstablehlo.tiny.update=true` and review the file's diff.

`tools/export.sh synthetic PACKAGE [--out FILE.gguf] [--seed 1]` (`serve.SyntheticGguf`) writes a
GGUF of random f32 weights for a package's slots, from its manifest alone (default
`PACKAGE.synthetic.gguf`). It has no model metadata and no tokenizer: the Java ports cannot load it,
but the package runs end to end on it, in the JVM (`HloPackages.open`) or in `tools/run_package.py`.
Only float slots can be filled (not `--weights raw`). The opt-in `TinyExportsTest` writes one per
tiny package (`DIR/tiny-<arch>-<variant>.synthetic.gguf`), and the opt-in
`HloPackagePythonTest.everyTinyPackageMatchesTheInterpreter` runs every tiny package on jaxlib and
IREE against the interpreter.

## Running a package without jinfer

`tools/run_package.py` runs a package directory (`program/ProgramPackage`: `manifest.json` +
program) on a GGUF with jaxlib's XLA CPU, with no jinfer code: its own GGUF reader, weight slots by
GGUF name (raw block bytes for `i8` slots, F32 / F16 / BF16 tensors for float slots), zero initial
state carried between calls, the same entry selection as `HloRunner.forward`. Prompts are token ids
(no tokenizer; `--text` decodes the output roughly with the GGUF's vocabulary).

```bash
P=jota/jota-stablehlo/tools/jax-python.sh   # pinned jax / jaxlib venv, created with uv on first use
$P jinfer/jinfer-stablehlo/tools/run_package.py ~/.cache/jinfer/stablehlo-packages/<key> model.gguf \
    --feed <prompt token ids, comma-separated> --generate 16 --text
```

A float slot of a block-quantized tensor needs jinfer's host decode: export such packages with
`jinfer.hlo.weights=raw`. `--backend iree` with `tools/iree-python.sh` (pinned
`iree-base-compiler` / `iree-base-runtime`) compiles `program.mlir` once and keeps the module in the
package, shared with the Java IREE backend. On IREE CPU, `--min-rows 16` sends single tokens through
the padded 16-row entry, ~2.4× faster than its 1-row decode with raw weights; `iree-python.sh` also
sets `GLIBC_TUNABLES` so the runtime's large transient buffers are not mapped again on every call. The artifact is written for the oldest StableHLO version that holds the
program (1.0.0 for every exported architecture; the manifest's `stablehlo`), so jaxlib 0.12.1 (reads
up to 1.25.3) reads `program.vhlo.bc`; for a newer artifact the tool parses `program.mlir`. `HloPackagePythonTest` (opt-in,
`-Dstablehlo.jax.python=…/jax-python.sh`) checks it against the Java model and the interpreter.

## Notes

- `HloBuilder.topK` is a stable `stablehlo.sort` + `slice`: `chlo.top_k` has no VHLO form, so it
  cannot be written to a portable artifact (`topKChlo` emits it for text / XLA).
- `while` regions must not capture outer values (carry them as loop values); `whileLoop` checks it.
- `Attention.gqa` writes the cache with `dynamic_update_slice`, which clamps its start: callers keep
  `pos + rows ≤ contextCapacity`.
- RoPE schedules are reduced to frequencies `angles(1)` and `amplitude()`; YaRN is linear only up to
  float rounding (≈1e-5 relative on the rotated values).

Plans: `../../_arnaud/llm-to-stablehlo/TODO-qwen-to-stablehlo.md`,
`jinfer/_arnaud/TODO-stablehlo-module-api-and-impacts.md`, `../../_arnaud/llm-to-stablehlo/TODO-llm-to-stablehlo.md`.
