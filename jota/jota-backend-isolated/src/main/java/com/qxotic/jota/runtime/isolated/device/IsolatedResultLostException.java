package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.runtime.isolated.IsolatedException;

/**
 * Reading a tensor whose elements were held only by a child JVM that has died since: an execution
 * result stays in the child until it is read (phase B), so a crash loses the results not read yet.
 * Tensors read before the crash, and inputs uploaded from this JVM, are not affected.
 */
public final class IsolatedResultLostException extends IsolatedException {

    private final long childPid;

    IsolatedResultLostException(long childPid, long currentPid) {
        super(
                "An execution result held by child JVM pid "
                        + childPid
                        + " was lost: the child died before the result was read (current child: "
                        + (currentPid < 0 ? "none" : "pid " + currentPid)
                        + ")");
        this.childPid = childPid;
    }

    /** The pid of the dead child that held the result. */
    public long childPid() {
        return childPid;
    }
}
