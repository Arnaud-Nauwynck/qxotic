# jota-backend-isolated

Run risky native code — backends such as XLA or IREE, model loading, LLM calls — in a **child JVM**, so that a native crash fails the calls instead of killing your JVM.

A SIGSEGV, `abort()`, native OOM or driver hang inside native code cannot be caught by the JVM.
This module moves that code to a separate process, talks to it over a private Unix domain socket, and turns a child crash into an `IsolatedCrashException` that carries the exit code, the child's stderr tail and the HotSpot fatal error log (`hs_err_pid*.log`).

Pure Java, no native code. The process and transport core uses nothing from jota; the `isolated` device (package `device`) depends on `jota-stablehlo`. How it is built (processes, threads, packages, flows, with diagrams): [ARCHITECTURE.md](ARCHITECTURE.md). Remaining work: `../../_arnaud/isolated-jvms/TODO-backend-jvm-isolation.md`.

Why a separate process: HotSpot turns only a few native faults into Java errors, a SIGSEGV in a foreign function is fatal; native libraries (LLVM inside the IREE compiler and the XLA plugins) install their own signal handlers, so restoring the JVM's after each call narrows the window but does not make a crash recoverable; `abort()`, `exit()`, `std::terminate` or a GPU driver hang cannot be intercepted at all; GraalVM isolates and class loaders separate the heap, not the address space.
It is not a security sandbox: the child runs as the same user, with the same rights.

Two levels of use:
- **service level** (coarse, cheap): the child loads what it needs from a path (model weights never cross the channel) and exposes a few methods (`load`, `generate`...); per call traffic is kilobytes, negligible against the work done;
- **device level** (fine, transparent): the `isolated` jota device ships whole graphs and their tensors to a child running a real backend.

## Use

```java
try (IsolatedJvm child = IsolatedJvm.start(IsolationConfig.defaults())) {
    byte[] reply = child.invoke("llm", "generate", request);          // blocking
    child.callStreaming("llm", "generate", request, token -> show(token)) // streamed
         .get();
} catch (IsolatedCrashException e) {
    log.warn(e.report().summary());   // exit code, signal, hs_err header, stderr tail
}
```

`IsolatedSupervisor` keeps one child available, restarts it after a crash and replays state through `onStart` hooks (for example, reloading the model):

```java
var supervisor = new IsolatedSupervisor(config, 3, Duration.ofMinutes(5));
supervisor.onStart(jvm -> jvm.invoke("llm", "load", modelPath));
supervisor.invoke("llm", "generate", request);
```

Only crashes (`IsolatedCrashException`: died, killed for a timeout or a missed heartbeat, lost connection) count towards giving up; a child closed on purpose or a failing start hook does not.
`supervisor.enableWarmSpare()` keeps a second child started, its `onStart` hooks already run, in the background: after a crash the next call takes it at once instead of waiting for a JVM start and a model reload; it costs a second process holding what the hooks load (memory, a GPU context).
`supervisor.health()` is a snapshot for logs and metrics: state (`IDLE`, `RUNNING`, `DOWN`, `GAVE_UP`, `CLOSED`), pid and uptime, the ready spare's pid, starts, start failures, crashes (total and within the window), last crash; starts, crashes and giving up are also logged through `System.Logger`.

## The `isolated` jota device

With this module on the classpath, jota has an `isolated:0` device: a proxy that runs every graph in a child JVM on a real target device, so a crash of the target's native code fails the execution (`IsolatedCrashException`) and the next execution runs in a restarted child.

```java
Device isolated = DeviceType.fromId("isolated").deviceIndex(0);
Tensor y = Environment.with(Environment.withDefaultDevice(isolated),
        () -> x.to(isolated).matmul(w.to(isolated)).tanh());
```

It is never the default device (lowest priority).
Each graph is exported to a portable StableHLO artifact, sent once per child (then referred to by its SHA-256), and converted back to TIR in the child; the child reschedules it into kernels unless the target compiles whole graphs (xla, iree).
A graph seen before skips the export: the parent caches artifacts by `TirGraphKey` (an exact structural key from `jota-stablehlo`, also used by the xla backend).
Inputs and the result travel inline in the frame up to 64 KiB, through a pooled shared memory file above (reused across calls, kept mapped by the child).
Tensors of the device live in host memory of the parent, mirrored in the child (resident buffers, on by default):
- an execution result stays in the child (on the target device, e.g. an XLA buffer) and the parent fetches it on its first host read, so chained executions never copy intermediates;
- an input uploaded from the parent is kept by the child too, so weights cross the process boundary once;
- an input whose memory has a buffer in the current child is passed by handle;
- a host read keeps the mirror, a write through `Memory.base()` drops it; a segment obtained from `base()` must not be written after the memory was used by a later execution;
- an unreachable memory releases its child buffer (sent with the next call); the child never evicts one on its own;
- a crash loses the results the child held and the parent had not read: reading one throws `IsolatedResultLostException`; tensors read before the crash are uploaded again to the new child.

Settings are looked up like the other backends', first match wins: `-D` system property, environment variable (`JOTA_ISOLATED_TARGET`...), `./config/jota.properties`, `~/jota/jota.properties`.

| setting | meaning |
|---|---|
| `jota.isolated.target` | the device the child runs on: `panama` (default), `xla`, `iree`, `cuda:1`...; a comma-separated list gives one `isolated:<i>` device per entry, each with its own child |
| `jota.isolated.jvmOptions` | extra JVM options of the child, separated by spaces (e.g. `-Xmx8g`) |
| `jota.isolated.callTimeoutSeconds` | abandon an execution after this long and kill the child (default: wait) |
| `jota.isolated.maxRestarts`, `jota.isolated.restartWindowSeconds` | crashes tolerated within the window before the device gives up (default 3 within 300) |
| `jota.isolated.logDir` | directory of the child's logs, one `child-<start time>.out` / `.err` pair per start, and its `hs_err` files (default: a private temp directory per child) |
| `jota.isolated.maxLogFiles` | starts whose logs are kept in `logDir` (default 10) |
| `jota.isolated.warmSpare` | `true`: keep a second child started to take over at once after a crash (default `false`) |
| `jota.isolated.resident` | `true` (default): results stay in the child until read, uploaded inputs are kept there; `false`: every execution copies its inputs and its result, so a crash never loses a result |
| `jota.isolated.inlineLimitBytes` | data regions up to this size travel inside the message, larger ones through a pooled shared memory file (default 65536; 0: always shared memory; at most a quarter of the 256 MiB frame limit) |
| `jota.isolated.env.<NAME>` | environment variable of the child, e.g. `jota.isolated.env.CUDA_VISIBLE_DEVICES=1`, `jota.isolated.env.LD_LIBRARY_PATH=...` (system properties and files only) |
| any other `jota.*` system property | passed on to the child, so the target's own settings (`jota.xla.plugin`...) reach it |

Any setting can be overridden for one device with `jota.isolated.<i>.<name>`, e.g. two GPUs, each in its own process:

```properties
jota.isolated.target=cuda:0,cuda:0
jota.isolated.0.env.CUDA_VISIBLE_DEVICES=0
jota.isolated.1.env.CUDA_VISIBLE_DEVICES=1
jota.isolated.1.jvmOptions=-Xmx16g
```

With several devices, each logs under `<logDir>/isolated-<i>`.

The child runs in the parent's working directory and inherits its environment, so the target backend reads the same `./config/jota.properties`, `~/jota/jota.properties` and variables as the parent, and relative paths mean the same in both.

## Writing a service (child side)

Implement `com.qxotic.jota.runtime.isolated.spi.IsolatedService` and list it in `META-INF/services/com.qxotic.jota.runtime.isolated.spi.IsolatedService` on the child's classpath (by default the child uses the parent's classpath).
Payloads are opaque bytes; `Wire` writes and reads typed fields.
`CallContext.emit` streams items, `CallContext.isCancelled` reports a cancel or timeout from the parent.
On the parent side, `IsolatedJvm.start(...)` returns the call's id with its future: `requestCancel(id)` asks the service to stop and still waits for its answer (e.g. a partial result), while cancelling the future gives up on the answer.
Pass bulk data (tensors, logits) through a `SharedMemoryFile` (in `/dev/shm` on Linux) instead of inline in frames.
For repeated calls, the creating side takes files from a `SharedMemoryPool` (size classes, bounded idle files; `discard()` the lease of a failed call, as the other side may still write into it) and the other side keeps them mapped with `SharedMemoryMappings` (checks the file identity on each open, so a recycled path is mapped again).

The built-in `system` service answers `ping`, `echo`, `pid`, `property`, `sleep`, `stream`, `fail`; its crash methods (`halt`, `segv`, `abort`) only work in a child started with `-Djota.isolated.testCrashes=true`.

## Behaviour

- The parent binds the socket in a private (`rwx------`) temp directory; the child connects and proves itself with a random token passed in its environment (not on the command line, visible in `ps`). No port, no network exposure.
- Frames are `int length | byte type | long callId | payload`, big-endian, length-checked (`maxFrameBytes`, default 256 MiB); types `HELLO`, `REQUEST`, `RESPONSE`, `ERROR`, `STREAM`, `CANCEL`, `GOODBYE`, `PING` / `PONG`. Payloads are opaque bytes, never Java serialization; a remote exception arrives as `IsolatedRemoteException` (remote class name, message, the child's stack trace as its cause), never as the remote class itself.
- Each side writes frames from a single writer thread (a thread interrupted while writing would close the channel).
- One worker thread by default (`serverThreads`): native libraries often keep per-thread state.
- Cancelling is a flag, never a thread interrupt: interrupting native code is unsafe.
- A call timeout cancels the call; with `timeoutAction(KILL)` it kills the child instead, since a native call that hangs never sees the flag.
- `heartbeat(interval, timeout)` pings the child's I/O thread and kills a child that stops answering (wedged but alive); long calls do not trip it.
- The child halts as soon as the parent's socket closes or the parent process exits.
- When the work directory's path is too long for a Unix domain socket (more than 100 bytes: macOS allows 104, Linux 108), the socket is bound in a short private directory under `/tmp` instead, deleted once the child is connected.
- Shared memory files are named `jota-shm-<creator pid>-*.bin`; a new `SharedMemoryPool` deletes those whose creator is gone (a parent killed before it could delete them would otherwise hold RAM in `/dev/shm`).
- A clean `close()` deletes the temp work directory unless it holds an `hs_err` file.
- With `logDirectory(dir)` each start writes its own `child-<start time>.out` / `.err` (and `hs_err_pid<pid>.log`) there, the newest `maxLogFiles` starts are kept, and the crash report names the files; without it, the output goes to `child.out` / `child.err` in the temp work directory, and a supervisor keeps only the work directory of the last crashed child.
- A crash report (`IsolatedCrashException.report()`) has the exit code and what it means (the signal on Unix, the NTSTATUS such as `0xC0000005 EXCEPTION_ACCESS_VIOLATION` on Windows), the `hs_err` header (fault, problematic frame), the tail of the child's stderr and the paths of its output files; a child that exits before connecting (bad JVM option, missing class) reports its stderr too.

## Costs and limits

- A child start costs a JVM start (≈ 0.3–1 s with the parent's classpath); a model load usually dominates. `warmSpare` hides it after a crash.
- A small frame round trip over the Unix socket is ≈ 10–30 µs: free per token, too much per tensor op, hence the device ships whole graphs only.
- The child has its own heap; data loaded there from a file (a mapped model) lives only in the child.
- Device: a multi-output graph returns its first output only (as every jota engine); a view of a resident buffer that is not the whole memory (offset, slice, strided) is fetched and uploaded again instead of sliced in the child; the child keeps every buffer until the parent's memory is collected, and the parent's GC does not see the child's memory pressure.
- Stream items are handed to `onItem` on the parent's reader thread: a slow consumer delays every other call's frames of that child (and the socket then throttles the child). Hand items off to another thread if the consumer can be slow.
- Tested on Linux only; Windows (NTSTATUS exit codes decoded, temp dir instead of `/dev/shm`) and macOS (short socket path fallback) have not been run.

## Test

```bash
cd jota && mvn -pl jota-backend-isolated test              # core + device tests
cd jota && mvn -pl jota-backend-isolated -Pisolated test   # + the shared tensor testkit on isolated:0
# the same testkit with another target in the child (-Pisolated puts xla and iree on the classpath)
cd jota && mvn -pl jota-backend-isolated -Pisolated test -Djota.isolated.target=xla -Djota.xla.plugin=/path/pjrt_c_api_cpu_plugin.so
cd jota && mvn -pl jota-backend-isolated -Pisolated test -Djota.isolated.target=iree -Djota.iree.compiler.lib=/path/libIREECompiler.so
```

The tests crash real children (halt, SIGKILL, a real SIGSEGV and a libc `abort()` through FFM, SIGSTOP for the heartbeat, SIGKILL of a parent JVM) and check that the test JVM survives and no child is left behind.
