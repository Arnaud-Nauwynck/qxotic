package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.Device;
import com.qxotic.jota.memory.Memory;
import java.lang.foreign.MemorySegment;

/** A host segment attributed to {@code device}: parent memory, or a slice of a call's region. */
record HostMemory(Device device, MemorySegment base) implements Memory<MemorySegment> {

    @Override
    public long byteSize() {
        return base.byteSize();
    }

    @Override
    public boolean isReadOnly() {
        return base.isReadOnly();
    }

    @Override
    public long memoryGranularity() {
        return Byte.BYTES;
    }
}
