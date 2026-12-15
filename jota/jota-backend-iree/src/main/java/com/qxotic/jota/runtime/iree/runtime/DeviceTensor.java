package com.qxotic.jota.runtime.iree.runtime;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

/**
 * A buffer view held on an {@link IreeDevice}, passed to {@link IreeModule#call(String,
 * java.util.List, java.util.List)} without a copy. Either host memory bound to the device ({@link
 * IreeDevice#importHost}: it keeps its {@link HostTensor} reachable, and the memory must stay valid
 * until {@link #close}), or a call output kept on the device ({@link IreeModule#call(String,
 * java.util.List, java.util.List, int)}: IREE owns the memory, {@link #read} copies it out).
 */
public final class DeviceTensor implements AutoCloseable {

    private final IreeDevice device;
    private final HostTensor host;
    private final int elementType;
    private final long[] shape;
    private final long byteSize;
    private volatile MemorySegment view;

    DeviceTensor(IreeDevice device, HostTensor host, MemorySegment view) {
        this(device, host, host.elementType(), host.shape(), host.data().byteSize(), view);
    }

    DeviceTensor(
            IreeDevice device,
            HostTensor host,
            int elementType,
            long[] shape,
            long byteSize,
            MemorySegment view) {
        this.device = device;
        this.host = host;
        this.elementType = elementType;
        this.shape = shape.clone();
        this.byteSize = byteSize;
        this.view = view;
    }

    /** The host tensor whose memory this view wraps; null for a call output. */
    public HostTensor host() {
        return host;
    }

    /** {@link IreeElementType} code. */
    public int elementType() {
        return elementType;
    }

    public long[] shape() {
        return shape.clone();
    }

    /** Dense row-major size in bytes. */
    public long byteSize() {
        return byteSize;
    }

    /**
     * Copies the contents into a new segment of {@code arena} (64-byte aligned), as a host tensor.
     *
     * @throws UnsupportedOperationException if the library is older than shim ABI 3
     */
    public HostTensor read(Arena arena) {
        MemorySegment data = arena.allocate(Math.max(byteSize, 1), 64).asSlice(0, byteSize);
        device.read(this, data);
        return new HostTensor(elementType, shape, data);
    }

    IreeDevice device() {
        return device;
    }

    MemorySegment view() {
        MemorySegment v = view;
        if (v == null) {
            throw new IllegalStateException("device tensor is closed");
        }
        return v;
    }

    /** Releases the view (the call that used it last keeps its own reference while it runs). */
    @Override
    public void close() {
        MemorySegment v;
        synchronized (this) {
            v = view;
            view = null;
        }
        if (v != null) {
            device.releaseView(v);
        }
    }
}
