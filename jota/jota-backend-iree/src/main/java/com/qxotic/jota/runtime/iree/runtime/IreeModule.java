package com.qxotic.jota.runtime.iree.runtime;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;

/**
 * A compiled {@code .vmfb} loaded on an {@link IreeDevice}, in its own session (VM context). A
 * module compiled from a plain {@code func.func @main} is named {@code module}, so its entry point
 * is {@code module.main}.
 */
public final class IreeModule implements AutoCloseable {

    /** Entry point of a program exported by {@code TirToStableHlo.export(graph)}. */
    public static final String MAIN = "module.main";

    private final IreeDevice device;
    private final Arena arena;
    private MemorySegment session;

    IreeModule(IreeDevice device, MemorySegment session, Arena arena) {
        this.device = device;
        this.session = session;
        this.arena = arena;
    }

    /**
     * Runs {@code function} synchronously: inputs are copied to device buffers, outputs copied back
     * into new native host segments (dense, row-major).
     */
    public List<HostTensor> call(String function, List<HostTensor> inputs) {
        MemorySegment s;
        synchronized (this) {
            s = session;
        }
        if (s == null) {
            throw new IllegalStateException("IREE module is closed");
        }
        return device.call(s, function, inputs);
    }

    /**
     * {@link #call(String, List)} with {@code resident} tensors ({@link IreeDevice#importHost})
     * passed first, without a copy, then {@code inputs}, copied as there.
     */
    public List<HostTensor> call(
            String function, List<DeviceTensor> resident, List<HostTensor> inputs) {
        MemorySegment s;
        synchronized (this) {
            s = session;
        }
        if (s == null) {
            throw new IllegalStateException("IREE module is closed");
        }
        return device.call(s, function, resident, inputs);
    }

    /**
     * A call's outputs: the first ones copied to the host, the rest kept on the device (the caller
     * closes those).
     */
    public record Outputs(List<HostTensor> read, List<DeviceTensor> kept) {

        public Outputs {
            read = List.copyOf(read);
            kept = List.copyOf(kept);
        }
    }

    /**
     * {@link #call(String, List, List)} copying only the first {@code read} outputs to the host and
     * keeping the others on the device, to pass back to a later call as {@code resident} without a
     * round trip through host memory (shim ABI 3).
     */
    public Outputs call(
            String function, List<DeviceTensor> resident, List<HostTensor> inputs, int read) {
        if (read < 0) {
            throw new IllegalArgumentException("read < 0: " + read);
        }
        MemorySegment s;
        synchronized (this) {
            s = session;
        }
        if (s == null) {
            throw new IllegalStateException("IREE module is closed");
        }
        return device.call(s, function, resident, inputs, read);
    }

    @Override
    public synchronized void close() {
        if (session != null) {
            device.releaseSession(session);
            session = null;
            arena.close();
        }
    }
}
