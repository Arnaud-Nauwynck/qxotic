package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.DataType;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.util.ArrayList;
import java.util.List;

/**
 * Payload of {@code jota.device.execute}: which program, and where its inputs and output are: in
 * the call's data region (a shared memory file, or bytes inline in the frame for small calls), or
 * in a buffer the child already holds (phase B).
 *
 * @param key SHA-256 of the program bytes; the child caches converted programs by it
 * @param program the portable StableHLO artifact, or null when the child should know {@code key}
 * @param shmPath the shared memory file holding the region, or null when it is {@code inline}
 * @param inline the region itself (inputs filled, output space zero), or null
 * @param release child buffers to release before running (their memories are unreachable)
 */
record ExecuteRequest(
        String key,
        byte[] program,
        String shmPath,
        byte[] inline,
        List<Slot> inputs,
        Slot output,
        long[] release) {

    /**
     * One dense row-major array: at {@code offset} in the region, or child buffer {@code handle}
     * when it is not 0. With {@code keep}, the child keeps a copy (an input) or the array itself
     * (the output) as a buffer and answers its handle; a kept output takes no region space.
     */
    record Slot(DataType dataType, long[] dims, long offset, long handle, boolean keep) {

        Slot(DataType dataType, long[] dims, long offset) {
            this(dataType, dims, offset, 0, false);
        }

        static Slot resident(DataType dataType, long[] dims, long handle) {
            return new Slot(dataType, dims, -1, handle, false);
        }

        long elements() {
            long n = 1;
            for (long d : dims) {
                n *= d;
            }
            return n;
        }

        long byteSize() {
            return dataType.byteSizeFor(elements());
        }

        /** True when the bytes travel in the region. */
        boolean inRegion() {
            return handle == 0;
        }
    }

    ExecuteRequest {
        inputs = List.copyOf(inputs);
        release = release == null ? new long[0] : release;
    }

    ExecuteRequest withProgram(byte[] bytes) {
        return new ExecuteRequest(key, bytes, shmPath, inline, inputs, output, release);
    }

    byte[] encode() {
        Wire.Writer w = Wire.writer().string(key).bool(program != null);
        if (program != null) {
            w.bytes(program);
        }
        w.bool(shmPath != null);
        if (shmPath != null) {
            w.string(shmPath);
        } else {
            w.bytes(inline);
        }
        w.i32(inputs.size());
        inputs.forEach(s -> slot(w, s));
        slot(w, output);
        ChildBuffers.releases(w, release);
        return w.toByteArray();
    }

    static ExecuteRequest decode(byte[] payload) {
        Wire.Reader r = Wire.reader(payload);
        String key = r.string();
        byte[] program = r.bool() ? r.bytes() : null;
        String shmPath = null;
        byte[] inline = null;
        if (r.bool()) {
            shmPath = r.string();
        } else {
            inline = r.bytes();
        }
        int n = r.i32();
        List<Slot> inputs = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            inputs.add(slot(r));
        }
        Slot output = slot(r);
        return new ExecuteRequest(
                key, program, shmPath, inline, inputs, output, ChildBuffers.releases(r));
    }

    private static void slot(Wire.Writer w, Slot s) {
        w.string(WireTypes.name(s.dataType())).i32(s.dims().length);
        for (long d : s.dims()) {
            w.i64(d);
        }
        w.i64(s.offset()).i64(s.handle()).bool(s.keep());
    }

    private static Slot slot(Wire.Reader r) {
        DataType dt = WireTypes.of(r.string());
        long[] dims = new long[r.i32()];
        for (int i = 0; i < dims.length; i++) {
            dims[i] = r.i64();
        }
        return new Slot(dt, dims, r.i64(), r.i64(), r.bool());
    }

    /**
     * Answer of {@code jota.device.execute}.
     *
     * @param keptInputs the handles of the inputs marked {@code keep}, in input order
     * @param outputHandle the handle of the kept output, or 0
     * @param output the output bytes for an inline region whose output is not kept, else empty
     */
    record Reply(long[] keptInputs, long outputHandle, byte[] output) {

        byte[] encode() {
            Wire.Writer w = Wire.writer().i32(keptInputs.length);
            for (long h : keptInputs) {
                w.i64(h);
            }
            return w.i64(outputHandle).bytes(output).toByteArray();
        }

        static Reply decode(byte[] payload) {
            Wire.Reader r = Wire.reader(payload);
            long[] kept = new long[r.i32()];
            for (int i = 0; i < kept.length; i++) {
                kept[i] = r.i64();
            }
            return new Reply(kept, r.i64(), r.bytes());
        }
    }
}
