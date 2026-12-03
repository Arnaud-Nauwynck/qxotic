package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.runtime.isolated.IsolatedJvm;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.SharedMemoryPool;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Parent side of the buffers an {@code isolated} device keeps in its child JVM (phase B): fetches a
 * child-resident buffer into a host segment, and collects the handles of unreachable {@link
 * IsolatedMemory memories}, which the next call to the child releases.
 *
 * <p>The child never evicts a buffer on its own: a result that was not read yet exists nowhere
 * else. Its memory is bounded by what the parent keeps reachable.
 */
final class ChildBuffers {

    /** Counters for tests and diagnostics. */
    static final AtomicLong FETCHES = new AtomicLong();

    /** Inputs passed to the child by handle instead of their bytes. */
    static final AtomicLong REUSES = new AtomicLong();

    /** Inputs uploaded once and kept by the child. */
    static final AtomicLong KEPT_INPUTS = new AtomicLong();

    /** Results left in the child. */
    static final AtomicLong RESIDENT_RESULTS = new AtomicLong();

    static final AtomicLong RELEASES = new AtomicLong();

    private final IsolatedSupervisor supervisor;
    private final long inlineLimit;
    private final boolean resident;

    /** Files for regions above {@link #inlineLimit}, reused across calls. */
    private final SharedMemoryPool sharedMemory = new SharedMemoryPool();

    /** {pid, handle} of buffers no memory refers to any more. */
    private final ConcurrentLinkedQueue<long[]> released = new ConcurrentLinkedQueue<>();

    ChildBuffers(IsolatedSupervisor supervisor, long inlineLimit, boolean resident) {
        if (inlineLimit < 0) {
            throw new IllegalArgumentException("inlineLimit < 0: " + inlineLimit);
        }
        this.supervisor = Objects.requireNonNull(supervisor, "supervisor");
        this.inlineLimit = inlineLimit;
        this.resident = resident;
    }

    IsolatedSupervisor supervisor() {
        return supervisor;
    }

    long inlineLimit() {
        return inlineLimit;
    }

    /** True when results stay in the child and uploaded inputs are kept there. */
    boolean resident() {
        return resident;
    }

    SharedMemoryPool sharedMemory() {
        return sharedMemory;
    }

    /** Queues the release of {@code handle} in child {@code pid}; sent with the next call. */
    void release(long pid, long handle) {
        released.add(new long[] {pid, handle});
    }

    /** The queued handles of child {@code pid}; those of dead children are dropped. */
    long[] drainReleases(long pid) {
        List<Long> handles = new ArrayList<>();
        for (long[] entry; (entry = released.poll()) != null; ) {
            if (entry[0] == pid) {
                handles.add(entry[1]);
            }
        }
        RELEASES.addAndGet(handles.size());
        return handles.stream().mapToLong(Long::longValue).toArray();
    }

    /**
     * Copies buffer {@code handle} of child {@code pid} into {@code dst} (exactly its byte size).
     *
     * @throws IsolatedResultLostException if that child is no longer the current one
     */
    void fetch(long pid, long handle, MemorySegment dst) {
        IsolatedJvm jvm = supervisor.get();
        if (jvm.pid() != pid) {
            throw new IsolatedResultLostException(pid, jvm.pid());
        }
        FETCHES.incrementAndGet();
        long bytes = dst.byteSize();
        if (bytes <= inlineLimit) {
            byte[] reply = jvm.invoke(DeviceService.NAME, "fetch", fetchRequest(pid, handle, null));
            check(reply.length, bytes);
            MemorySegment.copy(MemorySegment.ofArray(reply), 0, dst, 0, bytes);
            return;
        }
        try (SharedMemoryPool.Lease lease = sharedMemory.acquire(bytes)) {
            String path = lease.file().path().toString();
            try {
                jvm.invoke(DeviceService.NAME, "fetch", fetchRequest(pid, handle, path));
            } catch (RuntimeException e) {
                lease.discard();
                throw e;
            }
            MemorySegment.copy(lease.file().segment(), 0, dst, 0, bytes);
        }
    }

    private byte[] fetchRequest(long pid, long handle, String shmPath) {
        Wire.Writer w = Wire.writer().i64(handle).bool(shmPath != null);
        if (shmPath != null) {
            w.string(shmPath);
        }
        return releases(w, drainReleases(pid)).toByteArray();
    }

    static Wire.Writer releases(Wire.Writer w, long[] handles) {
        w.i32(handles.length);
        for (long h : handles) {
            w.i64(h);
        }
        return w;
    }

    static long[] releases(Wire.Reader r) {
        long[] handles = new long[r.i32()];
        for (int i = 0; i < handles.length; i++) {
            handles[i] = r.i64();
        }
        return handles;
    }

    private static void check(long got, long expected) {
        if (got != expected) {
            throw new IllegalStateException(
                    "The child returned " + got + " bytes, " + expected + " expected");
        }
    }

    void close() {
        sharedMemory.close();
    }
}
