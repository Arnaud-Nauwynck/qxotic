package com.qxotic.jota.runtime.iree.runtime;

import java.lang.foreign.MemorySegment;

/**
 * Host memory bound to an {@link IreeDevice} as a buffer view ({@link IreeDevice#importHost}),
 * passed to {@link IreeModule#call(String, java.util.List, java.util.List)} without a copy. It
 * keeps its {@link HostTensor} reachable; the memory must stay valid until {@link #close}.
 */
public final class DeviceTensor implements AutoCloseable {

    private final IreeDevice device;
    private final HostTensor host;
    private volatile MemorySegment view;

    DeviceTensor(IreeDevice device, HostTensor host, MemorySegment view) {
        this.device = device;
        this.host = host;
        this.view = view;
    }

    /** The host tensor whose memory this view wraps. */
    public HostTensor host() {
        return host;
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
