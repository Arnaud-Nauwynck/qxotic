# jota-backend-isolated — architecture

How the module is built: processes, threads, packages, and the main flows. What it does and how to configure it is in the [README](README.md).

## Two processes

The parent (your JVM) never runs the risky native code. It starts a child JVM, talks to it over a private Unix domain socket, and passes bulk data through shared memory files.

```mermaid
flowchart LR
    subgraph parent["Parent JVM"]
        app["application"]
        sup["IsolatedSupervisor<br/>restart, warm spare, health"]
        jvm["IsolatedJvm<br/>reader / writer / heartbeat threads"]
        subgraph dev["device (jota isolated:i)"]
            prov["IsolatedRuntimeProvider"]
            eng["IsolatedComputeEngine<br/>export + program cache"]
            mem["IsolatedMemoryDomain<br/>IsolatedMemory"]
            cb["ChildBuffers"]
            pool["SharedMemoryPool"]
        end
        app --> sup
        app -- "jota tensors on isolated:i" --> prov
        prov --> eng
        prov --> mem
        eng --> cb
        eng --> pool
        eng --> sup
        cb --> sup
        sup --> jvm
    end

    subgraph child["Child JVM"]
        main["IsolatedServerMain<br/>reader / workers / writer"]
        sys["SystemService<br/>system"]
        ds["DeviceService<br/>jota.device"]
        user["your IsolatedService"]
        maps["SharedMemoryMappings"]
        conv["StableHloToTirConverter"]
        target["target runtime<br/>panama / xla / iree / cuda"]
        main --> sys
        main --> ds
        main --> user
        ds --> maps
        ds --> conv
        conv --> target
    end

    jvm <== "Unix domain socket<br/>frames" ==> main
    pool -. "/dev/shm files" .- maps
```

The process layer (root package, `wire`, `server`, `spi`) uses nothing from jota: any native work (an LLM call, a model load) can be isolated as a service.
The `device` package builds a jota device on top of it and depends on `jota-stablehlo` (the portable graph format) and jota's runtime SPI.

## Packages

```mermaid
flowchart TB
    spi["spi<br/>IsolatedService, CallContext"]
    wire["wire<br/>Frame, FrameType, FrameIO, Wire"]
    root["root<br/>IsolatedJvm, IsolatedSupervisor, IsolationConfig,<br/>SharedMemoryFile / Pool / Mappings, exceptions"]
    server["server<br/>IsolatedServerMain, SystemService"]
    device["device<br/>IsolatedRuntimeProvider, IsolatedDeviceRuntime,<br/>IsolatedComputeEngine, IsolatedMemory(Domain),<br/>ChildBuffers, DeviceService, ExecuteRequest, IsolatedSettings"]
    stablehlo["jota-stablehlo<br/>TirToStableHlo, StableHloToTirConverter, TirGraphKey"]
    jota["jota runtime SPI<br/>DeviceRuntimeProvider, ComputeEngine, MemoryDomain"]

    root --> wire
    root --> server
    server --> wire
    server --> spi
    device --> root
    device --> server
    device --> spi
    device --> wire
    device --> stablehlo
    device --> jota
```

Service discovery uses `ServiceLoader` on both sides:
- `META-INF/services/com.qxotic.jota.runtime.spi.DeviceRuntimeProvider` → `IsolatedRuntimeProvider` (parent: the `isolated` device);
- `META-INF/services/com.qxotic.jota.runtime.isolated.spi.IsolatedService` → `DeviceService` (child: `jota.device`); `SystemService` is built in.

## Starting a child

```mermaid
sequenceDiagram
    autonumber
    participant P as IsolatedJvm.start (parent)
    participant OS as OS
    participant C as IsolatedServerMain (child)

    P->>OS: private work dir (rwx------), bind Unix socket<br/>(short /tmp dir if the path exceeds 100 bytes)
    P->>OS: spawn java ... IsolatedServerMain <socket><br/>token in the environment, not on the command line
    par accept or early exit
        P->>P: wait for accept()
    and
        OS-->>P: process.onExit() → crash report with stderr<br/>(bad JVM option, missing class)
    end
    C->>P: connect
    C->>C: watch the parent process: halt(3) when it exits
    C->>P: HELLO (protocol version, pid, token)
    P->>P: check version, token and pid = the spawned process
    P->>P: start reader + writer threads (and heartbeat if configured)
    Note over P,C: ready: calls may flow
```

## A call

Frames are `int length | byte type | long callId | payload`, big-endian and length-checked. Each side writes from one writer thread; the child runs calls on a fixed worker pool (`serverThreads`, default 1, because native libraries often keep per-thread state).

```mermaid
sequenceDiagram
    autonumber
    participant A as caller
    participant W as parent writer
    participant R as parent reader
    participant CR as child reader
    participant CW as child worker
    participant CWr as child writer

    A->>W: invoke / callStreaming → future (callId)
    W->>CR: REQUEST(callId, service, method, payload)
    CR->>CW: dispatch to the service
    loop streaming
        CW->>CWr: CallContext.emit(item)
        CWr->>R: STREAM(callId, item)
        R->>A: onItem(item) on the reader thread
    end
    alt success
        CWr->>R: RESPONSE(callId, bytes)
        R->>A: complete future
    else service threw
        CWr->>R: ERROR(callId, class, message, stack)
        R->>A: IsolatedRemoteException
    end
    opt cancel or timeout
        A->>W: CANCEL(callId): a flag the service polls, never an interrupt
        Note over A,CW: timeoutAction(KILL): kill the child instead,<br/>a hung native call never sees the flag
    end
    opt heartbeat
        W->>CR: PING
        CR->>R: PONG, answered by the child's reader:<br/>long calls do not trip it
    end
```

## Crash and restart

```mermaid
sequenceDiagram
    autonumber
    participant A as caller
    participant S as IsolatedSupervisor
    participant J as IsolatedJvm (old)
    participant C as child (old)
    participant N as IsolatedJvm (new or warm spare)

    C--xC: SIGSEGV / abort / OOM / missed heartbeat
    J->>J: process exit or connection lost
    J->>J: CrashReport: exit code + signal/NTSTATUS,<br/>hs_err header, stderr tail, log paths
    J-->>A: every pending call fails: IsolatedCrashException
    A->>S: next call
    alt crashes in window ≤ maxRestarts
        S->>N: take the warm spare, or start a child
        S->>N: run onStart hooks (reload model, ...)
        S->>N: forward the call
    else too many crashes
        S-->>A: GAVE_UP: every call fails for good
    end
```

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> RUNNING: first call starts a child
    RUNNING --> DOWN: crash, or child closed
    DOWN --> RUNNING: next call starts a child (or takes the spare)
    DOWN --> GAVE_UP: more than maxRestarts crashes within the window
    IDLE --> CLOSED: close()
    RUNNING --> CLOSED: close()
    DOWN --> CLOSED: close()
    GAVE_UP --> CLOSED: close()
```

Only `IsolatedCrashException` counts as a crash; a child closed on purpose or a failing start hook does not.

## The isolated device: one execution

```mermaid
sequenceDiagram
    autonumber
    participant T as jota (lazy tensor)
    participant E as IsolatedComputeEngine
    participant P as SharedMemoryPool
    participant D as DeviceService (child)
    participant G as target runtime (child)

    T->>E: execute(TIR graph, input memories)
    E->>E: TirGraphKey → cached artifact + SHA-256,<br/>else TirToStableHlo export (portable StableHLO)
    E->>E: program bytes only if this child's pid has not seen the key
    loop each input
        alt the memory has a buffer in this child
            E->>E: pass its handle
        else host bytes
            E->>E: copy into the data region
        end
    end
    alt region ≤ inlineLimitBytes (64 KiB)
        E->>D: execute(ExecuteRequest with the region inline)
    else
        E->>P: lease a shared memory file
        E->>D: execute(ExecuteRequest with the file path)
    end
    D->>D: release handles of unreachable memories
    D->>D: program by key, else StableHLO → TIR (cached)
    alt target compiles graphs (xla, iree)
        D->>G: run the whole graph
    else
        D->>G: run the kernel steps of jota's scheduler
    end
    D->>D: keep the output (and uploaded inputs) as child buffers
    D-->>E: Reply: handles
    E-->>T: IsolatedMemory holding the result's handle,<br/>host segment not filled yet
```

A program the child does not know (it was restarted) is answered with `unknown program`; the engine resends it with its bytes.

## Memory of the isolated device

An `IsolatedMemory` is a host segment in the parent plus, optionally, a buffer of the current child holding the same elements (a mirror).

```mermaid
stateDiagram-v2
    [*] --> Host: allocate / write from the host
    Host --> Mirrored: used as an input (uploaded, kept by the child)
    [*] --> ChildOnly: execution result (resident)
    ChildOnly --> Mirrored: first host read: fetch from the child
    Mirrored --> Mirrored: host read (hostForRead keeps the mirror)
    Mirrored --> Host: base() handed out for writing: mirror dropped
    ChildOnly --> Lost: child crashed before the read
    Mirrored --> Host: child crashed: uploaded again on next use
    Lost --> [*]: reading throws IsolatedResultLostException
    Host --> [*]: unreachable
    Mirrored --> [*]: unreachable: Cleaner queues a release
    ChildOnly --> [*]: unreachable: Cleaner queues a release
```

Releases travel with the next call to the child (`ExecuteRequest.release`); the child never evicts a buffer on its own, since a result not read yet exists nowhere else.
With `jota.isolated.resident=false` there is no mirror: every execution copies its inputs and its result.

## Shared memory

```mermaid
flowchart LR
    subgraph parent
        pool["SharedMemoryPool<br/>size classes (≤ 12.5 % or 1 MiB waste),<br/>bounded idle list"]
        lease["Lease<br/>one call at a time;<br/>discard() after a failed call"]
    end
    subgraph shm["/dev/shm"]
        f["jota-shm-&lt;creator pid&gt;-*.bin"]
    end
    subgraph child
        maps["SharedMemoryMappings<br/>kept mapped; file identity checked,<br/>a recycled path is mapped again"]
    end
    pool --> lease --> f
    maps --> f
    pool -. "on creation: delete files whose creator pid is gone" .-> f
```

## Threads

| side | thread | role |
|---|---|---|
| parent | `isolated-accept` | waits for the child's connection at start-up |
| parent | reader (per child) | reads frames, completes futures, runs stream callbacks |
| parent | writer (per child) | the only writer of the socket (an interrupted writer would close it) |
| parent | heartbeat (optional) | sends PING, kills a child whose PONG is late |
| parent | supervisor spare starter (optional) | starts the warm spare and runs its hooks |
| child | reader | reads frames; answers PING; sets cancel flags; halts when the parent closes |
| child | `isolated-worker` × `serverThreads` | runs service calls |
| child | writer | the only writer of the socket |
| child | parent watcher | `ProcessHandle.parent().onExit()` → `halt(3)` |

## Design rules

- A crash in the child must never reach the parent: no lock is held across a remote call, every wait has a failure path (process exit, connection loss, heartbeat, timeout).
- Bytes only on the wire: no Java serialization; a remote exception arrives as `IsolatedRemoteException` (class name, message, remote stack as cause).
- Cancel is a flag, never an interrupt: interrupting native code is unsafe.
- The child exits with `halt`, never `exit`: a wedged native library must not keep it alive in a shutdown hook.
- Not a security sandbox: the child runs as the same user; the socket's private directory and the token keep other local processes out.
