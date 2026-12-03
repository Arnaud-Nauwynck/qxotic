package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.memory.Memory;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.util.Objects;

/**
 * Memory of an {@code isolated} device: a host segment in this JVM, plus optionally a buffer of the
 * child JVM holding the same elements (a "child mirror", phase B).
 *
 * <p>An execution result keeps its elements in the child and leaves the host segment unfilled; the
 * next execution that reads the whole memory passes the buffer's handle instead of the bytes. The
 * host segment is fetched from the child on the first host access. A read through {@link
 * #hostForRead()} (element reads, copy sources) keeps the mirror; {@link #base()} hands out a
 * segment the caller may write, so it drops the mirror. An input uploaded from the host is kept by
 * the child as well, so the next execution reading it sends only its handle: a segment obtained
 * from {@link #base()} must not be written after the memory was used by a later execution.
 *
 * <p>A child crash loses the results it held and had not sent yet: reading one throws {@link
 * IsolatedResultLostException}. Unreachable memories release their child buffer through a {@link
 * Cleaner} (sent with the next call to the child).
 */
final class IsolatedMemory implements Memory<MemorySegment> {

    private static final Cleaner CLEANER = Cleaner.create();

    private final Device device;
    private final MemorySegment host;
    private final Mirror mirror;
    private final Memory<MemorySegment> reader = new Reader();

    /** The cleaner's state (must not reference the memory); its monitor guards it. */
    private static final class Mirror implements Runnable {
        final ChildBuffers buffers;
        long pid;
        long handle;
        DataType dataType;
        long elements;
        boolean hostStale;

        Mirror(ChildBuffers buffers) {
            this.buffers = buffers;
        }

        synchronized void drop() {
            if (handle != 0) {
                buffers.release(pid, handle);
            }
            handle = 0;
            dataType = null;
            hostStale = false;
        }

        @Override
        public void run() {
            drop();
        }
    }

    /** Read-only face of this memory: {@link #base()} keeps the child mirror. */
    private final class Reader implements Memory<MemorySegment> {
        @Override
        public long byteSize() {
            return host.byteSize();
        }

        @Override
        public boolean isReadOnly() {
            return true;
        }

        @Override
        public Device device() {
            return device;
        }

        @Override
        public MemorySegment base() {
            return hostForRead();
        }

        @Override
        public long memoryGranularity() {
            return Byte.BYTES;
        }
    }

    IsolatedMemory(Device device, MemorySegment host, ChildBuffers buffers) {
        this.device = Objects.requireNonNull(device, "device");
        this.host = Objects.requireNonNull(host, "host");
        this.mirror = new Mirror(Objects.requireNonNull(buffers, "buffers"));
        CLEANER.register(this, mirror);
    }

    @Override
    public Device device() {
        return device;
    }

    /**
     * The host segment, for reading and writing: fetched first if a child result has not been read
     * yet, and no longer mirrored in the child.
     */
    @Override
    public MemorySegment base() {
        synchronized (mirror) {
            syncHost();
            mirror.drop();
            return host;
        }
    }

    /** The host segment, for reading only: fetched first if needed; the child mirror stays. */
    MemorySegment hostForRead() {
        synchronized (mirror) {
            syncHost();
            return host;
        }
    }

    /** This memory seen through {@link #hostForRead()}, to pass to host read operations. */
    Memory<MemorySegment> reader() {
        return reader;
    }

    private void syncHost() {
        if (mirror.handle != 0 && mirror.hostStale) {
            long bytes = mirror.dataType.byteSizeFor(mirror.elements);
            mirror.buffers.fetch(mirror.pid, mirror.handle, host.asSlice(0, bytes));
            mirror.hostStale = false;
        }
    }

    /**
     * Makes buffer {@code handle} of child {@code pid} this memory's mirror. With {@code
     * hostStale}, the buffer is the only copy (an execution result) until the next host access.
     */
    void setMirror(long pid, long handle, DataType dataType, long elements, boolean hostStale) {
        synchronized (mirror) {
            mirror.drop();
            mirror.pid = pid;
            mirror.handle = handle;
            mirror.dataType = dataType;
            mirror.elements = elements;
            mirror.hostStale = hostStale;
        }
    }

    /** The handle of the mirror holding exactly these elements in child {@code pid}, else 0. */
    long handleFor(long pid, DataType dataType, long elements) {
        synchronized (mirror) {
            if (mirror.handle == 0
                    || mirror.pid != pid
                    || mirror.dataType != dataType
                    || mirror.elements != elements) {
                return 0;
            }
            return mirror.handle;
        }
    }

    /** True while a child result has not been copied to the host. */
    boolean isHostStale() {
        synchronized (mirror) {
            return mirror.handle != 0 && mirror.hostStale;
        }
    }

    /** True while the elements are held by a child (whether or not the host copy is current). */
    boolean hasChildMirror() {
        synchronized (mirror) {
            return mirror.handle != 0;
        }
    }

    @Override
    public long byteSize() {
        return host.byteSize();
    }

    @Override
    public boolean isReadOnly() {
        return host.isReadOnly();
    }

    @Override
    public long memoryGranularity() {
        return Byte.BYTES;
    }
}
