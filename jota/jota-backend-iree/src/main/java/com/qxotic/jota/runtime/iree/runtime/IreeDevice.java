package com.qxotic.jota.runtime.iree.runtime;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.iree.JotaConfig;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.OptionalInt;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * An IREE runtime instance with one HAL device, e.g. {@code local-task} (multi-threaded CPU),
 * {@code local-sync} (CPU, calling thread) or {@code cuda}. Compiled modules are loaded on it with
 * {@link #load(byte[])}.
 *
 * <p>Thread-safe: native calls on the device and its modules are serialized on this object.
 */
public final class IreeDevice implements AutoCloseable {

    private final IreeRuntimeLibrary lib;
    private final String uri;
    private MemorySegment instance;
    private MemorySegment device;

    private IreeDevice(IreeRuntimeLibrary lib, String uri) {
        this.lib = lib;
        this.uri = uri;
    }

    /** Creates an instance with every compiled-in driver and the device named by {@code uri}. */
    public static IreeDevice create(IreeRuntimeLibrary lib, String uri) {
        Objects.requireNonNull(lib, "lib");
        Objects.requireNonNull(uri, "uri");
        var d = new IreeDevice(lib, uri);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ADDRESS);
            OptionalInt workers = IreeConfig.taskWorkers(JotaConfig.global());
            if (workers.isPresent()) {
                if (lib.parseFlags == null) {
                    throw new IreeRuntimeException(
                            IreeConfig.TASK_WORKERS
                                    + " needs a newer "
                                    + lib.path()
                                    + ": rebuild src/main/native");
                }
                String flag = "--task_topology_group_count=" + workers.getAsInt();
                lib.check(
                        (MemorySegment) lib.parseFlags.invokeExact(arena.allocateFrom(flag)),
                        "IREE runtime flags " + flag);
            }
            lib.check((MemorySegment) lib.instanceCreate.invokeExact(out), "IREE instance create");
            d.instance = out.get(ADDRESS, 0);
            lib.check(
                    (MemorySegment)
                            lib.deviceCreate.invokeExact(d.instance, arena.allocateFrom(uri), out),
                    "IREE device create '" + uri + "'");
            d.device = out.get(ADDRESS, 0);
            return d;
        } catch (IreeRuntimeException e) {
            d.close();
            throw e;
        } catch (Throwable t) {
            d.close();
            throw new IreeRuntimeException("IREE device create '" + uri + "'", t);
        }
    }

    public String uri() {
        return uri;
    }

    /**
     * The device allocator's byte counters, cumulative since the device was created. Buffers
     * imported with {@link #importHost} are not counted: only memory the allocator obtained.
     */
    public record Statistics(
            long hostPeak,
            long hostAllocated,
            long hostFreed,
            long devicePeak,
            long deviceAllocated,
            long deviceFreed) {

        /** Bytes allocated and not yet freed, host plus device. */
        public long live() {
            return hostAllocated - hostFreed + deviceAllocated - deviceFreed;
        }
    }

    /**
     * This device's allocator statistics.
     *
     * @throws UnsupportedOperationException if the library is older than shim ABI 3
     */
    public synchronized Statistics statistics() {
        if (!lib.supportsStatistics()) {
            throw new UnsupportedOperationException(
                    "allocator statistics need shim ABI 3, "
                            + lib.path()
                            + " has "
                            + lib.abiVersion());
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(JAVA_LONG, 6);
            lib.deviceStatistics.invokeExact(device, out);
            return new Statistics(
                    out.getAtIndex(JAVA_LONG, 0),
                    out.getAtIndex(JAVA_LONG, 1),
                    out.getAtIndex(JAVA_LONG, 2),
                    out.getAtIndex(JAVA_LONG, 3),
                    out.getAtIndex(JAVA_LONG, 4),
                    out.getAtIndex(JAVA_LONG, 5));
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE allocator statistics", t);
        }
    }

    /**
     * Loads a compiled {@code .vmfb} into a new session on this device. The bytes are copied into
     * native memory kept alive until the returned module is closed.
     */
    public synchronized IreeModule load(byte[] vmfb) {
        ensureOpen();
        Arena arena = Arena.ofShared();
        MemorySegment session = MemorySegment.NULL;
        try {
            MemorySegment data = arena.allocate(vmfb.length, 64);
            MemorySegment.copy(vmfb, 0, data, ValueLayout.JAVA_BYTE, 0, vmfb.length);
            MemorySegment out = arena.allocate(ADDRESS);
            lib.check(
                    (MemorySegment) lib.sessionCreate.invokeExact(instance, device, out),
                    "IREE session create");
            session = out.get(ADDRESS, 0);
            lib.check(
                    (MemorySegment)
                            lib.sessionAppendModule.invokeExact(session, data, (long) vmfb.length),
                    "IREE module load");
            return new IreeModule(this, session, arena);
        } catch (Throwable t) {
            if (!session.equals(MemorySegment.NULL)) {
                releaseSession(session);
            }
            arena.close();
            if (t instanceof IreeRuntimeException e) {
                throw e;
            }
            throw new IreeRuntimeException("IREE module load", t);
        }
    }

    /** Calls {@code function} (e.g. {@code module.main}) of a loaded session. */
    /**
     * Binds {@code tensor}'s memory to this device without copying it (local CPU devices), for
     * {@link IreeModule#call(String, List, List)}: a large constant input, such as a weight, then
     * crosses to the device once instead of on every call. The memory must be native, 64-byte
     * aligned, and stay valid and unmodified until the returned tensor is closed.
     *
     * @throws UnsupportedOperationException if the runtime library predates shim ABI 2
     */
    /**
     * Copies {@code tensor} into a new device buffer that IREE owns (shim ABI 3): unlike {@link
     * #importHost}, the host memory may be reused or freed at once, even if a call later returns
     * the buffer as one of its outputs.
     */
    public synchronized DeviceTensor upload(HostTensor tensor) {
        ensureOpen();
        if (!lib.supportsResidentOutputs()) {
            throw new UnsupportedOperationException(
                    lib.path() + " has shim ABI " + lib.abiVersion() + ", upload needs 3");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment data = tensor.data();
            if (!data.isNative()) {
                data = arena.allocate(Math.max(1, data.byteSize()), 64).copyFrom(data);
            }
            MemorySegment out = arena.allocate(ADDRESS);
            lib.check(
                    (MemorySegment)
                            lib.bufferViewUpload.invokeExact(
                                    device,
                                    arena.allocateFrom(JAVA_LONG, tensor.shape()),
                                    (long) tensor.shape().length,
                                    tensor.elementType(),
                                    data,
                                    tensor.data().byteSize(),
                                    out),
                    "IREE buffer upload");
            return new DeviceTensor(
                    this,
                    null,
                    tensor.elementType(),
                    tensor.shape(),
                    tensor.data().byteSize(),
                    out.get(ADDRESS, 0));
        } catch (IreeRuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE buffer upload", t);
        }
    }

    public synchronized DeviceTensor importHost(HostTensor tensor) {
        ensureOpen();
        if (!lib.supportsImport()) {
            throw new UnsupportedOperationException(
                    lib.path() + " has shim ABI " + lib.abiVersion() + ", import needs 2");
        }
        MemorySegment data = tensor.data();
        if (!data.isNative() || data.address() % 64 != 0) {
            throw new IllegalArgumentException(
                    "importHost needs native memory aligned to 64 bytes, got " + data);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ADDRESS);
            lib.check(
                    (MemorySegment)
                            lib.bufferViewImport.invokeExact(
                                    device,
                                    arena.allocateFrom(JAVA_LONG, tensor.shape()),
                                    (long) tensor.shape().length,
                                    tensor.elementType(),
                                    data,
                                    data.byteSize(),
                                    out),
                    "IREE buffer import");
            return new DeviceTensor(this, tensor, out.get(ADDRESS, 0));
        } catch (IreeRuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE buffer import", t);
        }
    }

    synchronized void releaseView(MemorySegment view) {
        try {
            lib.bufferViewRelease.invokeExact(view);
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE buffer view release", t);
        }
    }

    synchronized List<HostTensor> call(
            MemorySegment session, String function, List<HostTensor> inputs) {
        return call(session, function, List.of(), inputs);
    }

    synchronized List<HostTensor> call(
            MemorySegment session,
            String function,
            List<DeviceTensor> resident,
            List<HostTensor> inputs) {
        return call(session, function, resident, inputs, Integer.MAX_VALUE).read();
    }

    /** The first {@code read} outputs are copied to the host, the rest kept on this device. */
    synchronized IreeModule.Outputs call(
            MemorySegment session,
            String function,
            List<DeviceTensor> resident,
            List<HostTensor> inputs,
            int read) {
        ensureOpen();
        if (read < Integer.MAX_VALUE && !lib.supportsResidentOutputs()) {
            throw new UnsupportedOperationException(
                    lib.path() + " has shim ABI " + lib.abiVersion() + ", kept outputs need 3");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ADDRESS);
            lib.check(
                    (MemorySegment)
                            lib.callCreate.invokeExact(session, arena.allocateFrom(function), out),
                    "IREE call '" + function + "'");
            MemorySegment call = out.get(ADDRESS, 0);
            try {
                for (int i = 0; i < resident.size(); i++) {
                    DeviceTensor r = resident.get(i);
                    if (r.device() != this) {
                        throw new IllegalArgumentException(
                                "resident input " + i + " belongs to another device");
                    }
                    lib.check(
                            (MemorySegment) lib.callPushBufferView.invokeExact(call, r.view()),
                            "IREE resident input " + i + " of '" + function + "'");
                }
                for (int i = 0; i < inputs.size(); i++) {
                    HostTensor in = inputs.get(i);
                    MemorySegment shape = arena.allocateFrom(JAVA_LONG, in.shape());
                    MemorySegment data = in.data();
                    if (!data.isNative()) {
                        data = arena.allocate(data.byteSize(), 64).copyFrom(data);
                    }
                    lib.check(
                            (MemorySegment)
                                    lib.callPushInput.invokeExact(
                                            call,
                                            shape,
                                            (long) in.shape().length,
                                            in.elementType(),
                                            data,
                                            data.byteSize()),
                            "IREE input " + (resident.size() + i) + " of '" + function + "'");
                }
                lib.check(
                        (MemorySegment) lib.callInvoke.invokeExact(call),
                        "IREE invoke '" + function + "'");
                long count = (long) lib.callOutputCount.invokeExact(call);
                var outputs = new ArrayList<HostTensor>((int) Math.min(count, read));
                var kept = new ArrayList<DeviceTensor>((int) Math.max(0, count - read));
                try {
                    for (long k = 0; k < count; k++) {
                        lib.check(
                                (MemorySegment) lib.callPopOutput.invokeExact(call, out),
                                "IREE output " + k + " of '" + function + "'");
                        MemorySegment view = out.get(ADDRESS, 0);
                        if (k >= read) {
                            kept.add(keep(view));
                            continue;
                        }
                        try {
                            outputs.add(read(session, view));
                        } finally {
                            lib.bufferViewRelease.invokeExact(view);
                        }
                    }
                } catch (Throwable t) {
                    for (DeviceTensor d : kept) {
                        d.close();
                    }
                    throw t;
                }
                return new IreeModule.Outputs(outputs, kept);
            } finally {
                lib.callRelease.invokeExact(call);
            }
        } catch (IreeRuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE call '" + function + "'", t);
        }
    }

    /** Wraps an output view this call owns (released if wrapping fails). */
    private DeviceTensor keep(MemorySegment view) throws Throwable {
        try {
            int rank = (int) (long) lib.bufferViewRank.invokeExact(view);
            long[] shape = new long[rank];
            for (int i = 0; i < rank; i++) {
                shape[i] = (long) lib.bufferViewDim.invokeExact(view, (long) i);
            }
            int elementType = (int) lib.bufferViewElementType.invokeExact(view);
            long bytes = (long) lib.bufferViewByteLength.invokeExact(view);
            return new DeviceTensor(this, null, elementType, shape, bytes, view);
        } catch (Throwable t) {
            lib.bufferViewRelease.invokeExact(view);
            throw t;
        }
    }

    /** Copies {@code tensor} into {@code target} ({@code tensor.byteSize()} bytes, native). */
    synchronized void read(DeviceTensor tensor, MemorySegment target) {
        ensureOpen();
        if (!lib.supportsResidentOutputs()) {
            throw new UnsupportedOperationException(
                    lib.path() + " has shim ABI " + lib.abiVersion() + ", device read needs 3");
        }
        if (tensor.device() != this) {
            throw new IllegalArgumentException("tensor belongs to another device");
        }
        try {
            lib.check(
                    (MemorySegment)
                            lib.deviceRead.invokeExact(
                                    device, tensor.view(), target, tensor.byteSize()),
                    "IREE device read");
        } catch (IreeRuntimeException | IllegalStateException e) {
            throw e;
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE device read", t);
        }
    }

    private HostTensor read(MemorySegment session, MemorySegment view) throws Throwable {
        int rank = (int) (long) lib.bufferViewRank.invokeExact(view);
        long[] shape = new long[rank];
        for (int i = 0; i < rank; i++) {
            shape[i] = (long) lib.bufferViewDim.invokeExact(view, (long) i);
        }
        int elementType = (int) lib.bufferViewElementType.invokeExact(view);
        long bytes = (long) lib.bufferViewByteLength.invokeExact(view);
        MemorySegment data = Arena.ofAuto().allocate(Math.max(bytes, 1), 64).asSlice(0, bytes);
        lib.check(
                (MemorySegment) lib.bufferViewRead.invokeExact(session, view, data, bytes),
                "IREE output read");
        return new HostTensor(elementType, shape, data);
    }

    synchronized void releaseSession(MemorySegment session) {
        try {
            lib.sessionRelease.invokeExact(session);
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE session release", t);
        }
    }

    private void ensureOpen() {
        if (device == null) {
            throw new IllegalStateException("IREE device " + uri + " is closed");
        }
    }

    @Override
    public synchronized void close() {
        try {
            if (device != null && !device.equals(MemorySegment.NULL)) {
                lib.deviceRelease.invokeExact(device);
            }
            if (instance != null && !instance.equals(MemorySegment.NULL)) {
                lib.instanceRelease.invokeExact(instance);
            }
        } catch (Throwable t) {
            throw new IreeRuntimeException("IREE device close", t);
        } finally {
            device = null;
            instance = null;
        }
    }
}
