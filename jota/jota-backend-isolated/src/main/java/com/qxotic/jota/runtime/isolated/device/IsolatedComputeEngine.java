package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.Environment;
import com.qxotic.jota.Layout;
import com.qxotic.jota.ir.tir.ScalarInput;
import com.qxotic.jota.ir.tir.TIRGraph;
import com.qxotic.jota.ir.tir.TIRNode;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.ComputeEngine;
import com.qxotic.jota.runtime.isolated.IsolatedJvm;
import com.qxotic.jota.runtime.isolated.IsolatedRemoteException;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.SharedMemoryPool;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.tir.TirGraphKey;
import com.qxotic.jota.stablehlo.tir.TirToStableHlo;
import com.qxotic.jota.tensor.Tensor;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Executes TIR graphs in the child JVM: exports the graph to a portable StableHLO artifact, lays
 * the inputs out in one data region (inline in the frame when small, a shared memory file
 * otherwise), calls {@code jota.device.execute}, and copies the result into this device's host
 * memory, or, with resident buffers (phase B, the default), leaves it in the child: the result's
 * {@link IsolatedMemory} holds the child buffer's handle and fetches the bytes on its first host
 * access, and an input whose memory has a buffer in the current child is passed by handle. An input
 * uploaded from the host is kept by the child too, so weights cross the process boundary once.
 *
 * <p>A graph seen before skips the export: a {@link TirGraphKey} cache maps it to its encoded
 * program and SHA-256 key. A program is sent to a child once: later calls send only its key. No
 * lock is held across the remote call, so a child crash fails the call (with {@link
 * com.qxotic.jota.runtime.isolated.IsolatedCrashException}), never this JVM; the supervisor starts
 * a new child for the next call.
 */
final class IsolatedComputeEngine implements ComputeEngine {

    /** Default inline limit: regions up to 64 KiB travel inside the frame. */
    static final long DEFAULT_INLINE_LIMIT = 64 << 10;

    private static final long ALIGNMENT = 64;

    /** Counters for tests and diagnostics. */
    static final AtomicLong EXECUTIONS = new AtomicLong();

    static final AtomicLong PROGRAMS_SENT = new AtomicLong();
    static final AtomicLong SHARED_MEMORY_CALLS = new AtomicLong();

    /** StableHLO exports (graph-key cache misses). */
    static final AtomicLong EXPORTS = new AtomicLong();

    /** Entries of the graph-key cache (the child's program cache holds 256). */
    static final int GRAPH_CACHE_SIZE = 256;

    /** An exported graph: its portable artifact and the artifact's SHA-256 key. */
    private record Exported(byte[] program, String key) {}

    private final Map<TirGraphKey, Exported> exported =
            new LinkedHashMap<>(16, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<TirGraphKey, Exported> eldest) {
                    return size() > GRAPH_CACHE_SIZE;
                }
            };

    private final IsolatedMemoryDomain memoryDomain;
    private final ChildBuffers buffers;
    private final IsolatedSupervisor supervisor;

    /** The program keys the child with pid {@link #knownPid} has received. */
    private final Set<String> knownKeys = ConcurrentHashMap.newKeySet();

    private volatile long knownPid = -1;

    IsolatedComputeEngine(IsolatedMemoryDomain memoryDomain) {
        this.memoryDomain = Objects.requireNonNull(memoryDomain, "memoryDomain");
        this.buffers = memoryDomain.buffers();
        this.supervisor = buffers.supervisor();
    }

    @Override
    public Device device() {
        return memoryDomain.device();
    }

    @Override
    public MemoryView<?> execute(TIRGraph graph, List<Tensor> inputs) {
        if (graph.inputs().size() != inputs.size()) {
            throw new IllegalArgumentException(
                    "Expected " + graph.inputs().size() + " inputs but got " + inputs.size());
        }
        TIRNode output = graph.outputs().getFirst();
        DataType outType = output.dataType();
        WireTypes.name(outType);
        Exported exportedGraph = export(graph);
        byte[] program = exportedGraph.program();
        String key = exportedGraph.key();

        IsolatedJvm jvm = supervisor.get();
        long pid = jvm.pid();
        boolean resident = buffers.resident();
        // null where the input is passed by handle
        List<MemoryView<?>> views = new ArrayList<>(inputs.size());
        List<ExecuteRequest.Slot> slots = new ArrayList<>(inputs.size());
        // the memories whose upload the child keeps, in input order
        List<IsolatedMemory> kept = new ArrayList<>();
        List<MemoryView<?>> alive = new ArrayList<>(inputs.size());
        long offset = 0;
        for (int i = 0; i < inputs.size(); i++) {
            TIRNode input = graph.inputs().get(i);
            MemoryView<?> view = inputs.get(i).materialize();
            alive.add(view);
            if (view.dataType() != input.dataType()) {
                throw new IllegalArgumentException(
                        "input "
                                + input
                                + " expects "
                                + input.dataType()
                                + " but got "
                                + view.dataType());
            }
            WireTypes.name(input.dataType());
            long[] dims =
                    input instanceof ScalarInput
                            ? new long[0]
                            : input.shape().flattenModes().toArray();
            IsolatedMemory whole = resident ? wholeMemory(view) : null;
            if (whole != null) {
                long elements = new ExecuteRequest.Slot(input.dataType(), dims, 0).elements();
                long handle = whole.handleFor(pid, input.dataType(), elements);
                if (handle != 0) {
                    ChildBuffers.REUSES.incrementAndGet();
                    views.add(null);
                    slots.add(ExecuteRequest.Slot.resident(input.dataType(), dims, handle));
                    continue;
                }
                kept.add(whole);
            }
            ExecuteRequest.Slot slot =
                    new ExecuteRequest.Slot(input.dataType(), dims, offset, 0, whole != null);
            views.add(view);
            slots.add(slot);
            offset = align(offset + slot.byteSize());
        }
        long[] outDims = output.shape().flattenModes().toArray();
        ExecuteRequest.Slot out =
                resident
                        ? new ExecuteRequest.Slot(outType, outDims, 0, 0, true)
                        : new ExecuteRequest.Slot(outType, outDims, offset);
        long total = Math.max(1, resident ? offset : offset + out.byteSize());

        EXECUTIONS.incrementAndGet();
        try {
            if (total <= buffers.inlineLimit()) {
                ExecuteRequest.Reply reply;
                try (Arena arena = Arena.ofConfined()) {
                    MemorySegment region = arena.allocate(total, ALIGNMENT);
                    fill(region, views, slots);
                    byte[] request = region.toArray(ValueLayout.JAVA_BYTE);
                    reply =
                            call(
                                    jvm,
                                    new ExecuteRequest(
                                            key,
                                            null,
                                            null,
                                            request,
                                            slots,
                                            out,
                                            buffers.drainReleases(pid)),
                                    program);
                }
                return finish(reply, pid, kept, slots, output, out, null);
            }
            SHARED_MEMORY_CALLS.incrementAndGet();
            try (SharedMemoryPool.Lease lease = buffers.sharedMemory().acquire(total)) {
                MemorySegment shm = lease.file().segment();
                fill(shm, views, slots);
                String path = lease.file().path().toString();
                ExecuteRequest.Reply reply;
                try {
                    reply =
                            call(
                                    jvm,
                                    new ExecuteRequest(
                                            key,
                                            null,
                                            path,
                                            null,
                                            slots,
                                            out,
                                            buffers.drainReleases(pid)),
                                    program);
                } catch (RuntimeException e) {
                    // a timed-out child may still write into it: never reuse it
                    lease.discard();
                    throw e;
                }
                return finish(reply, pid, kept, slots, output, out, shm);
            }
        } finally {
            // the inputs' memories must not be cleaned (released in the child) during the call
            Reference.reachabilityFence(alive);
        }
    }

    /** The {@code isolated} memory the view covers exactly (densely, row-major), else null. */
    private static IsolatedMemory wholeMemory(MemoryView<?> view) {
        if (view.memory() instanceof IsolatedMemory memory
                && view.byteOffset() == 0
                && view.isRowMajorContiguous()
                && view.dataType().byteSizeFor(view.shape().size()) == memory.byteSize()) {
            return memory;
        }
        return null;
    }

    /** Records the buffers the child kept, and builds the result view. */
    private MemoryView<MemorySegment> finish(
            ExecuteRequest.Reply reply,
            long pid,
            List<IsolatedMemory> kept,
            List<ExecuteRequest.Slot> slots,
            TIRNode output,
            ExecuteRequest.Slot out,
            MemorySegment shm) {
        long[] handles = reply.keptInputs();
        if (handles.length != kept.size()) {
            throw new IllegalStateException(
                    "The child kept " + handles.length + " inputs, " + kept.size() + " expected");
        }
        int k = 0;
        for (ExecuteRequest.Slot slot : slots) {
            if (slot.keep()) {
                kept.get(k).setMirror(pid, handles[k], slot.dataType(), slot.elements(), false);
                k++;
            }
        }
        ChildBuffers.KEPT_INPUTS.addAndGet(handles.length);
        if (out.keep()) {
            if (reply.outputHandle() == 0) {
                throw new IllegalStateException("The child did not keep the output");
            }
            ChildBuffers.RESIDENT_RESULTS.incrementAndGet();
            IsolatedMemory memory =
                    (IsolatedMemory)
                            memoryDomain
                                    .memoryAllocator()
                                    .allocateMemory(Math.max(out.byteSize(), 1));
            memory.setMirror(pid, reply.outputHandle(), out.dataType(), out.elements(), true);
            return MemoryView.of(memory, 0, out.dataType(), Layout.rowMajor(output.shape()));
        }
        MemorySegment bytes =
                shm != null
                        ? shm.asSlice(out.offset(), out.byteSize())
                        : MemorySegment.ofArray(reply.output());
        return resultView(bytes, output, out);
    }

    /** The graph's artifact and key, exported only on a graph-key cache miss. */
    private Exported export(TIRGraph graph) {
        TirGraphKey graphKey = TirGraphKey.of(graph);
        synchronized (exported) {
            Exported hit = exported.get(graphKey);
            if (hit != null) {
                return hit;
            }
        }
        EXPORTS.incrementAndGet();
        byte[] program = PortableArtifact.serialize(TirToStableHlo.export(graph));
        Exported fresh = new Exported(program, sha256(program));
        synchronized (exported) {
            exported.put(graphKey, fresh);
        }
        return fresh;
    }

    /** Calls the child, sending the program only if this child may not have it. */
    private ExecuteRequest.Reply call(IsolatedJvm jvm, ExecuteRequest request, byte[] program) {
        if (jvm.pid() != knownPid) {
            synchronized (knownKeys) {
                if (jvm.pid() != knownPid) {
                    knownKeys.clear();
                    knownPid = jvm.pid();
                }
            }
        }
        boolean known = knownKeys.contains(request.key());
        byte[] reply;
        try {
            reply = invoke(jvm, known ? request : request.withProgram(program), known);
        } catch (IsolatedRemoteException e) {
            if (!known
                    || e.remoteMessage() == null
                    || !e.remoteMessage().startsWith(DeviceService.UNKNOWN_PROGRAM)) {
                throw e;
            }
            // the child evicted it from its cache
            reply = invoke(jvm, request.withProgram(program), false);
        }
        knownKeys.add(request.key());
        return ExecuteRequest.Reply.decode(reply);
    }

    private static byte[] invoke(IsolatedJvm jvm, ExecuteRequest request, boolean known) {
        if (!known) {
            PROGRAMS_SENT.incrementAndGet();
        }
        return jvm.invoke(DeviceService.NAME, "execute", request.encode());
    }

    private MemoryView<MemorySegment> resultView(
            MemorySegment bytes, TIRNode output, ExecuteRequest.Slot out) {
        long size = out.byteSize();
        if (bytes.byteSize() < size) {
            throw new IllegalStateException(
                    "The child returned " + bytes.byteSize() + " bytes, " + size + " expected");
        }
        Memory<MemorySegment> memory =
                memoryDomain.memoryAllocator().allocateMemory(Math.max(size, 1));
        MemorySegment.copy(bytes, 0, memory.base(), 0, size);
        return MemoryView.of(memory, 0, out.dataType(), Layout.rowMajor(output.shape()));
    }

    // ---------------------------------------------------------------- inputs

    private void fill(
            MemorySegment region, List<MemoryView<?>> views, List<ExecuteRequest.Slot> slots) {
        for (int i = 0; i < views.size(); i++) {
            ExecuteRequest.Slot slot = slots.get(i);
            if (!slot.inRegion()) {
                continue;
            }
            MemorySegment src = hostRowMajor(views.get(i));
            long bytes = slot.byteSize();
            if (src.byteSize() < bytes) {
                throw new IllegalArgumentException(
                        "input " + i + " has " + src.byteSize() + " bytes, " + bytes + " expected");
            }
            MemorySegment.copy(src, 0, region, slot.offset(), bytes);
        }
    }

    /** The view's elements as a dense row-major host segment (a copy when needed). */
    private MemorySegment hostRowMajor(MemoryView<?> view) {
        long bytes = view.dataType().byteSizeFor(view.shape().size());
        if (view.isRowMajorContiguous()) {
            // read only: an isolated memory keeps its child mirror
            Object base =
                    view.memory() instanceof IsolatedMemory memory
                            ? memory.hostForRead()
                            : view.memory().base();
            if (base instanceof MemorySegment segment) {
                return segment.asSlice(view.byteOffset(), bytes);
            }
        }
        Memory<MemorySegment> memory =
                memoryDomain.memoryAllocator().allocateMemory(Math.max(bytes, 1));
        MemoryView<MemorySegment> dst =
                MemoryView.of(memory, 0, view.dataType(), Layout.rowMajor(view.shape()));
        copy(view, dst);
        return memory.base().asSlice(0, bytes);
    }

    @SuppressWarnings("unchecked")
    private void copy(MemoryView<?> src, MemoryView<MemorySegment> dst) {
        MemoryDomain<Object> srcDomain =
                (MemoryDomain<Object>) Environment.runtimeFor(src.memory().device()).memoryDomain();
        MemoryDomain.copy(srcDomain, (MemoryView<Object>) src, memoryDomain, dst);
    }

    /** The pool of shared memory files; closed with the device. */
    SharedMemoryPool sharedMemory() {
        return buffers.sharedMemory();
    }

    private static long align(long offset) {
        return (offset + ALIGNMENT - 1) & -ALIGNMENT;
    }

    static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
