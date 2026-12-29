# jota-backend-iree (experimental)

IREE as a jota backend compiler: TIR graphs exported to StableHLO by `jota-stablehlo`, compiled ahead of time into IREE `.vmfb` modules by the in-process IREE compiler (`libIREECompiler`, stable embedding C API), and run by the IREE C runtime (`libjota_iree_rt`, built from IREE sources by `src/main/native`), both bound with FFM.
Plan and remaining work: `_arnaud/TODO-adapter-iree.md`.

Status (phase A of the plan, host memory):

- `iree` device for jota (`IreeRuntimeProvider`, ServiceLoader): `Environment` can run on it like on any backend; each scheduled kernel step is exported, compiled and run by IREE.
  The shared jota-tensor / jota-memory suites pass on it (`-Piree`: 776 tests, 0 failures, 41 skipped by the testkit's own "panama-only" assumptions).
- `IreeGraphExecutor.execute(TIRGraph, inputs, outputDomain)`: export → compile (cached in memory and as `.vmfb` files on disk) → load → copy inputs in (strided views gathered to row-major) → call `module.main` → outputs as row-major host views;
- `IreeCompiler`: StableHLO text, MLIR bytecode or VHLO in, `.vmfb` bytes out, with diagnostics;
- `IreeDevice` / `IreeModule`: runtime instance + HAL device (`local-task`, `local-sync`), module sessions, calls on dense host tensors;
- `DeviceTensor`: a buffer view kept on the device between calls, passed as a call's leading `resident` inputs without a copy: host memory bound once (`IreeDevice.importHost`, shim ABI 2), a copy IREE owns (`IreeDevice.upload`, ABI 3), or a call output kept instead of read (`IreeModule.call(function, resident, inputs, read)`, ABI 3; `DeviceTensor.read` copies it out).
  jinfer-stablehlo's `IreeHloRunner` keeps the weights and the recurrent state this way.

Not there yet: device-resident memory for the jota `iree` device (every kernel step copies in and out), whole-graph compilation (jota's scheduler hands over one kernel step at a time), GPU drivers.

## Getting the compiler

```bash
uv venv iree-venv && VIRTUAL_ENV=$PWD/iree-venv uv pip install iree-base-compiler
python -c 'import iree.compiler.version as v; print(v.REVISIONS)'   # the IREE revision to build the runtime from
# -> iree-venv/lib/python3.*/site-packages/iree/compiler/_mlir_libs/libIREECompiler.so
```

## Building the runtime library

IREE ships its runtime as static libraries only; `src/main/native` links it into one shared object (runtime only: C, no LLVM, a few minutes).
Build it from the **same IREE revision as the compiler** (`ireeCompilerGetRevision()`, printed by `IreeCompilerTest`), with the `third_party/flatcc` submodule:

```bash
git clone https://github.com/iree-org/iree && git -C iree checkout <compiler revision>
git -C iree submodule update --init --depth 1 third_party/flatcc
# recommended for long-running programs at 5332c682 (see "TLSF slab growth" below):
git -C iree apply $PWD/jota-backend-iree/src/main/native/patches/iree-5332c682-tlsf-pool-scan-slabs.patch
# fixes a rare hang on local-task (see "Compute-slot release race" below):
git -C iree apply $PWD/jota-backend-iree/src/main/native/patches/iree-5332c682-compute-slot-release-aba.patch
# second half of the same hang, on top of the previous patch:
git -C iree apply $PWD/jota-backend-iree/src/main/native/patches/iree-5332c682-needs-drain-consume.patch
# fixes another rare hang on local-task (see "Stranded recording" below):
git -C iree apply $PWD/jota-backend-iree/src/main/native/patches/iree-5332c682-pending-recording-strand.patch
# optional: caches the VM's per-dispatch export lookup by name (Qwen4-35B: lookup time 327 -> 43 ms a decode token, decode token time unchanged):
git -C iree apply $PWD/jota-backend-iree/src/main/native/patches/iree-5332c682-export-cache.patch
```

With Maven, which also packages the library in the jar under `META-INF/native/<os>/<arch>/` (it is then found without any setting, extracted once to the jota cache):

```bash
cd jota && mvnd -pl jota-backend-iree -Piree-native -Diree.source.dir=/path/to/iree install
```

Or by hand, then point `jota.iree.runtime.lib` at the result:

```bash
cmake -S jota-backend-iree/src/main/native -B build-iree-rt -DCMAKE_BUILD_TYPE=Release -DIREE_SOURCE_DIR=$PWD/iree
cmake --build build-iree-rt --target jota_iree_rt -j
# -> build-iree-rt/libjota_iree_rt.so  (CPU drivers local-sync and local-task; -DJOTA_IREE_DRIVERS_GPU=ON for GPU ones)
```

## Configuration

Every key is looked up, first match wins, in:

1. the system property, `-Djota.iree.compiler.lib=...`;
2. the environment variable, the key in upper case with `_` for `.`: `JOTA_IREE_COMPILER_LIB`;
3. `./config/jota.properties`, relative to the working directory (under Maven tests: the module directory);
4. `~/jota/jota.properties`.

Blank values count as unset.
In a properties file a relative path resolves against the file's directory; `~/` expands to the user home everywhere.

| key | default | meaning |
|---|---|---|
| `jota.iree.compiler.lib` | none | `libIREECompiler.so` / `.dylib` / `IREECompiler.dll`, or the directory holding it |
| `jota.iree.runtime.lib` | packaged copy | `libjota_iree_rt.so` (see above), or the directory holding it; unset: the one packaged by `-Piree-native`, if any |
| `jota.iree.driver` | `local-task` | HAL driver / device URI modules run on: `local-task`, `local-sync`, ... |
| `jota.iree.task.workers` | IREE's choice | `local-task` worker threads, process-wide. Fewer workers use less CPU; whether they are faster depends on the program (many tiny dispatches: yes; fused kernels: no), so measure |
| `jota.iree.target.device` | `local` | `--iree-hal-target-device`: `local`, `cuda`, `hip`, `vulkan`, `metal` |
| `jota.iree.target.backends` | `llvm-cpu` | backends of the `local` device: `llvm-cpu` or `vmvx` |
| `jota.iree.target.cpu` | `host` | `--iree-llvmcpu-target-cpu` for `llvm-cpu` |
| `jota.iree.compiler.flags` | none | extra compiler flags, space separated, `"..."` to group; they come last and win |
| `jota.iree.format` | `text` | program sent to the compiler: `text` (MLIR) or `portable` (VHLO artifact) |
| `jota.iree.stablehlo.version` | `1.0.0` | StableHLO version of `portable` programs |
| `jota.iree.dump` | none | directory receiving every program sent to the compiler and its `.vmfb` |

Compiled modules are cached under `<KernelCachePaths.versionRoot()>/iree/<hash>.vmfb`; the key covers the program, the compiler flags and the compiler revision.

`JotaConfig` (the lookup) is generic and does not depend on IREE: `jota-backend-xla` has the same lookup as `XlaConfig`; both can move to one class in `jota-tensor`.

## Things worth knowing

- **Signal handlers.** LLVM inside `libIREECompiler` installs its own SIGSEGV / SIGBUS / SIGILL / ... handlers during `llvm-cpu` compiles, replacing the JVM's, and the JVM uses SIGSEGV for ordinary work: the next implicit null check then kills the JVM ("SIGSEGV in libc `syscall`", really LLVM re-raising with `tgkill`).
  `SignalHandlerGuard` captures the JVM's handlers before the compiler loads and restores them after every compiler call.
  For full safety (a JVM fault on another thread during the first `llvm-cpu` compile), preload the JVM's signal chaining: `LD_PRELOAD=$JAVA_HOME/lib/libjsig.so`.
- **f64 math on CPU.** IREE's default `llvm-cpu` output is a libc-free embedded ELF: f64 `cos`, `log`, ... have no built-in approximation and fail to link (`undefined symbol: cos`). The configured flags add `--iree-llvmcpu-link-embedded=false` (a system shared library, resolving them from the process's libm).
- **IREE bug: `reduce(convert(splat constant))`** returns one element instead of the sum (3.14, any target). `TirToStableHlo` folds the `convert` of a splat constant into a constant, so IREE never sees the pattern; details and reproducer in `_arnaud/DRAFT-iree-bug-reduce-convert-splat.md`.
- **f64 / i64.** IREE demotes f64 to f32 by default; the configured flags turn demotion of f64 and i64 off, since jota's data types are part of the program's meaning.
- **Shim ABI.** `jota_iree_rt_abi_version()` is checked on load; the binding accepts 1 to 3 and turns off what an older library lacks (`IreeRuntimeLibrary.supportsImport()`: 2, `supportsStatistics()` / `supportsResidentOutputs()`: 3).
  Rebuild `src/main/native` after pulling a change to `jota_iree_rt.c`.
- **TLSF slab growth (IREE bug, 5332c682).** On `local-task`, `queue_alloca` transients come from the device's default TLSF pool of 64 MiB slabs, not the HAL allocator (so `IreeDevice.statistics()` does not see them).
  A request tries only the last freed-into slab and a 4-entry ring of recent ones, then appends a slab; a slab freed while out of the ring is never searched again, and trimming never returns slabs.
  A program with many transients per call then grows by about a slab per call (Qwen4-35B decode: +64 MiB a call).
  `src/main/native/patches/iree-5332c682-tlsf-pool-scan-slabs.patch` scans every committed slab before growing (35B: flat at 42 slabs); `local-sync` does not pool and is not affected.
  `src/main/native/patches/iree-tlsf-slab-stranding-repro.py` reproduces it with the stock pip runtime (no custom build): two 40 + 24 MiB transients in a `stablehlo.while` grow RssAnon by 64 MiB a call per loop iteration on `local-task`, flat on `local-sync`.
  With the patch, `iree-benchmark-module` stays at 266 MiB peak RSS over 20 calls of that program (16 loop iterations) against 10.8 GiB without it.
  Reported upstream: https://github.com/iree-org/iree/issues/25586 (`main` had the same `tlsf_pool.c` on 2026-12-29); rerun the reproducer when moving to a new IREE revision and drop the patch once it stays flat.
  Build the runtime from a clean checkout of the compiler's revision with only the patches in `src/main/native/patches` applied, and check prefill as well as decode: a library relinked from an unrecorded scratch tree grew RssAnon by ~2.6 GiB per Qwen4-35B `prefill_32` call, while a clean 5332c682 + patch build stays flat (20 calls, 39.4 GiB; `-Djinfer.iree.statistics=true` prints RssAnon per call).
- **Compute-slot release race: `local-task` hang (IREE bug, 5332c682, same code on upstream `main` on 2026-12-23).** An invocation never returns: the caller waits on the fence and every `iree-worker` is idle.
  In `task/worker.c`, the last drainer of a compute slot decides to release it, then does so with a CAS on `active_drainers`. The tag in that counter changed only on release, so a second worker could enter and leave in between unnoticed.
  If that worker left meaning to come back (its reason is only in its local state, having consumed `needs_drain` / `retain_drain`), the first worker still put the process to sleep, with an unfinished command buffer in `compute_current`.
  `src/main/native/patches/iree-5332c682-compute-slot-release-aba.patch` also advances the tag on every entry, so an outdated release fails and the later worker decides.
  `src/main/native/patches/iree-compute-slot-release-repro.py` reproduces the hang with the stock pip runtime (a race: allow 15 minutes or more). Reported upstream: https://github.com/iree-org/iree/issues/25560; drop the patch once a fixed revision is used for both compiler and runtime.
  That patch is not enough by itself: with it, Qwen4-35B decode still hung on the 102nd of a series of fresh JVM runs.
  The last drainer also consumed `needs_drain` after it had left the slot.
  Delayed there, it could take the signal published for a later drainer that had looked before the new command buffer was installed, and that drainer then released the slot.
  The dump at the hang shows the buffer in `compute_current` with no worker ever having drained it.
  `src/main/native/patches/iree-5332c682-needs-drain-consume.patch` consumes the flag before draining and only reads it after leaving.
  With a 2 us busy-wait after leaving the slot, the reproducer's loop in `iree-run-module` hung 4 of 4 runs without the second patch and 0 of 4 with it.
  Not reported upstream yet.
- **Stranded recording: another `local-task` hang (IREE bug, 5332c682).** Same symptom as above, but no compute slot is occupied and the recording sits in `compute_pending` with `compute_current` empty.
  In `hal/drivers/local_task/task_queue.c`, an idle drainer holds the `compute_current` publication lock after finding `compute_pending` empty.
  A submitter that fails to take the lock pushes to `compute_pending`; a third worker consumes `needs_drain`, sees the lock held and leaves; the slot is released.
  `src/main/native/patches/iree-5332c682-pending-recording-strand.patch` moves every pending-to-current hop under the lock and has the submitter promote its own recording after pushing it.
  With a 2 us busy-wait inside the lock when `compute_pending` is empty, the same loop in `iree-run-module` hung 4 of 4 runs without the patch and 0 of 4 with it.
  Not reported upstream yet.
- **Proactor pool.** Since IREE 3.14, HAL devices need an async proactor pool in their create params; `jota_iree_rt_device_create` creates one, as `iree_runtime_instance_try_create_default_device` does.

## Tests

```bash
cd jota && mvnd -pl jota-backend-iree test           # module tests; compiler / runtime ones skip without both libraries
JOTA_IREE_COMPILER_LIB=/path/to/_mlir_libs JOTA_IREE_RUNTIME_LIB=/path/to/build-iree-rt mvnd -pl jota-backend-iree test
JOTA_IREE_COMPILER_LIB=... JOTA_IREE_RUNTIME_LIB=... mvnd -pl jota-backend-iree -Piree test   # + the shared suites on the iree device (~10 min, cold cache)
```
