package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Checkpoints of a runner in the layout of a jinfer checkpoint codec, described as data: an ordered
 * list of {@link Part parts}, each one either a state slot's rows {@code [from, to)} (one blob row
 * per position), a whole state slot, or bytes the program does not hold (written as zeros).
 *
 * <p>Pure-attention models ({@code Qwen3CheckpointCodec}, {@link #ofLayers}): for each layer in
 * order, its K rows then its V rows, in the cache's encoding (f16). The state slots are {@code
 * <layer>key_cache} and {@code <layer>value_cache}, {@code [Ctx, kvDim]}, as {@link LlmProgram}
 * exporters declare them.
 *
 * <p>A slot with fewer rows {@code W} than the context is a sliding-window ring: position {@code p}
 * is its row {@code p mod W}, read and written through the ring as {@code KvTransfer.ringSpan} does
 * (one blob row per position; a span longer than {@code W} reads aliased rows, and restoring in
 * ascending order leaves the newest row in each slot).
 *
 * <p>Models with recurrent layers ({@code Lfm2CheckpointCodec}) append whole state slots after the
 * KV rows ({@link #KvCheckpoints(List, List)}): each one's bytes as they are, whatever the span.
 * Parts the program does not export (an MTP layer's cache and state, a media RoPE delta) are {@link
 * Part.ZeroRows} / {@link Part.Zeros}: captured as zeros, skipped on restore, or, when {@link
 * Part.Zeros#checked() checked}, refused on restore unless zero.
 *
 * <p>Being data, a layout is saved with the program ({@link ProgramPackage}) and needs no model
 * code to run.
 */
public final class KvCheckpoints implements StateCheckpoints {

    /** One piece of a checkpoint, in blob order. */
    public sealed interface Part {
        /** {@code slot}'s rows {@code [from, to)}: one row per position (ring if fewer rows). */
        record Rows(String slot) implements Part {}

        /** {@code slot} whole, whatever the span. */
        record Whole(String slot) implements Part {}

        /** {@code rowBytes} per position not held by the program: zeros, skipped on restore. */
        record ZeroRows(long rowBytes) implements Part {}

        /**
         * {@code bytes} not held by the program: zeros; on restore skipped, or refused unless zero
         * when {@code checked} ({@code what} names them in the error).
         */
        record Zeros(long bytes, boolean checked, String what) implements Part {}

        /**
         * Per position {@code p}, {@code coordinates} i32 values all equal to {@code p}: the
         * position of each cache cell where the program does not keep one (text only, its cells sit
         * at their cache positions; Qwen4's {@code cellPosition}). Written on capture; on restore
         * checked, refused unless each equals its position ({@code what} names them).
         */
        record Positions(int coordinates, String what) implements Part {}
    }

    private final List<Part> parts;

    /**
     * {@code layers}: each layer's slot-name prefix, in the codec's order (e.g. {@code blk.0.}).
     */
    public KvCheckpoints(List<String> layers) {
        this(layers, List.of());
    }

    /**
     * {@code layers} as above, then the state slots {@code residues} (full names, e.g. {@code
     * blk.0.conv_state}) whole, in that order.
     */
    public KvCheckpoints(List<String> layers, List<String> residues) {
        this(partsOf(cachesOf(layers), residues), true);
    }

    private KvCheckpoints(List<Part> parts, boolean ignored) {
        this.parts = List.copyOf(parts);
    }

    /** The layout {@code parts}, in blob order. */
    public static KvCheckpoints of(List<Part> parts) {
        return new KvCheckpoints(parts, true);
    }

    /**
     * Cache slots given by full name ({@code caches}, e.g. one latent cache per MLA layer, {@code
     * blk.3.kv_cache}), each one blob row per position as above, then the {@code residues} whole.
     */
    public static KvCheckpoints ofCaches(List<String> caches, List<String> residues) {
        return new KvCheckpoints(partsOf(caches, residues), true);
    }

    /** The parts, in blob order. */
    public List<Part> parts() {
        return parts;
    }

    private static List<Part> partsOf(List<String> caches, List<String> residues) {
        List<Part> p = new ArrayList<>();
        for (String c : caches) {
            p.add(new Part.Rows(c));
        }
        for (String r : residues) {
            p.add(new Part.Whole(r));
        }
        return p;
    }

    private static List<String> cachesOf(List<String> layers) {
        List<String> c = new ArrayList<>();
        for (String l : layers) {
            c.add(l + "key_cache");
            c.add(l + "value_cache");
        }
        return c;
    }

    /** {@code blk.0.} … {@code blk.<n−1>.}. */
    public static KvCheckpoints ofLayers(int n) {
        String[] p = new String[n];
        for (int i = 0; i < n; i++) {
            p[i] = "blk." + i + ".";
        }
        return new KvCheckpoints(List.of(p));
    }

    /** Bytes of a checkpoint spanning {@code positions} in {@code runner}'s program. */
    @Override
    public long byteSize(HloRunner runner, int positions) {
        return byteSize(runner.manifest(), positions);
    }

    /** Bytes of a checkpoint spanning {@code positions} in a program of {@code manifest}. */
    public long byteSize(ProgramManifest manifest, int positions) {
        long perPosition = 0;
        long residue = 0;
        Map<String, Slot> slots = slots(manifest);
        for (Part part : parts) {
            if (part instanceof Part.Rows
                    || part instanceof Part.ZeroRows
                    || part instanceof Part.Positions) {
                perPosition += partBytes(slots, part, 1);
            } else {
                residue += partBytes(slots, part, 0);
            }
        }
        return Math.addExact(Math.multiplyExact(positions, perPosition), residue);
    }

    /** Captures {@code [from, to)} from {@code runner}, positioned at {@code to}. */
    @Override
    public void capture(HloRunner runner, int from, int to, MemorySegment blob) {
        if (runner.position() != to) {
            throw new IllegalStateException(
                    "runner position " + runner.position() + " != checkpoint endpoint " + to);
        }
        transfer(runner, from, to, blob, true);
    }

    /**
     * Restores {@code [from, to)} into {@code runner} without moving it: pair with {@link
     * HloRunner#resumeAt}.
     */
    @Override
    public void restore(HloRunner runner, int from, int to, MemorySegment blob) {
        transfer(runner, from, to, blob, false);
    }

    private void transfer(HloRunner r, int from, int to, MemorySegment blob, boolean capture) {
        if (from < 0 || from > to || to > r.manifest().contextCapacity()) {
            throw new IllegalArgumentException(
                    "span [" + from + "," + to + ") outside " + r.manifest().contextCapacity());
        }
        if (blob.byteSize() != byteSize(r, to - from)) {
            throw new IllegalArgumentException(
                    "checkpoint bytes " + blob.byteSize() + " != " + byteSize(r, to - from));
        }
        Map<String, Slot> slots = slots(r.manifest());
        if (!capture) { // refuse before changing anything
            long offset = 0;
            for (Part part : parts) {
                if (part instanceof Part.Zeros z && z.checked()) {
                    MemorySegment bytes = blob.asSlice(offset, z.bytes());
                    for (long b = 0; b < z.bytes(); b++) {
                        if (bytes.get(ValueLayout.JAVA_BYTE, b) != 0) {
                            throw new UnsupportedOperationException(
                                    "checkpoint has " + z.what() + ": not exported");
                        }
                    }
                }
                if (part instanceof Part.Positions p) {
                    checkPositions(blob, offset, from, to, p);
                }
                offset += partBytes(slots, part, to - from);
            }
        }
        Map<String, Integer> index = new HashMap<>();
        List<Slot> state = r.manifest().state();
        for (int i = 0; i < state.size(); i++) {
            index.put(state.get(i).name(), i);
        }
        long offset = 0;
        try (Arena arena = Arena.ofConfined()) {
            for (Part part : parts) {
                long bytes = partBytes(slots, part, to - from);
                switch (part) {
                    case Part.Rows rows ->
                            rows(r, index, rows.slot(), from, to, blob, offset, capture, arena);
                    case Part.Whole w -> {
                        int i = index(index, w.slot());
                        MemorySegment whole = blob.asSlice(offset, bytes);
                        if (capture) {
                            whole.copyFrom(r.readState(i, arena));
                        } else {
                            r.writeState(i, whole);
                        }
                    }
                    case Part.ZeroRows z -> {
                        if (capture) {
                            blob.asSlice(offset, bytes).fill((byte) 0);
                        }
                    }
                    case Part.Zeros z -> {
                        if (capture) {
                            blob.asSlice(offset, bytes).fill((byte) 0);
                        }
                    }
                    case Part.Positions p -> {
                        if (capture) {
                            positions(blob, offset, from, to, p.coordinates());
                        }
                    }
                }
                offset += bytes;
            }
        }
    }

    /** One cache slot's rows {@code [from, to)} ↔ the blob at {@code offset}. */
    private static void rows(
            HloRunner r,
            Map<String, Integer> index,
            String cache,
            int from,
            int to,
            MemorySegment blob,
            long offset,
            boolean capture,
            Arena arena) {
        if (from == to) {
            return; // no rows: neither read nor rewrite the slot (speculative rollbacks)
        }
        int i = index(index, cache);
        Slot slot = r.manifest().state().get(i);
        long row = rowBytes(slot);
        long w = slot.type().dim(0);
        boolean ring = w < r.manifest().contextCapacity();
        MemorySegment data = r.readState(i, arena);
        for (int done = 0, n = to - from; done < n; ) {
            int p = from + done;
            long at = ring ? p % w : p;
            int run = (int) Math.min(n - done, w - at); // stop at the ring edge
            MemorySegment rows = data.asSlice(at * row, run * row);
            MemorySegment part = blob.asSlice(offset, run * row);
            if (capture) {
                part.copyFrom(rows);
            } else {
                rows.copyFrom(part);
            }
            offset += run * row;
            done += run;
        }
        if (!capture) {
            r.writeState(i, data);
        }
    }

    private static long partBytes(Map<String, Slot> slots, Part part, int positions) {
        return switch (part) {
            case Part.Rows rows -> positions * rowBytes(slot(slots, rows.slot()));
            case Part.ZeroRows z -> positions * z.rowBytes();
            case Part.Whole w -> slotBytes(slot(slots, w.slot()));
            case Part.Zeros z -> z.bytes();
            case Part.Positions p -> (long) positions * p.coordinates() * Integer.BYTES;
        };
    }

    private static void positions(MemorySegment blob, long offset, int from, int to, int coords) {
        for (int p = from; p < to; p++) {
            for (int c = 0; c < coords; c++) {
                blob.set(ValueLayout.JAVA_INT_UNALIGNED, offset, p);
                offset += Integer.BYTES;
            }
        }
    }

    private static void checkPositions(
            MemorySegment blob, long offset, int from, int to, Part.Positions part) {
        for (int p = from; p < to; p++) {
            for (int c = 0; c < part.coordinates(); c++) {
                if (blob.get(ValueLayout.JAVA_INT_UNALIGNED, offset) != p) {
                    throw new UnsupportedOperationException(
                            "checkpoint has " + part.what() + ": not exported");
                }
                offset += Integer.BYTES;
            }
        }
    }

    private static int index(Map<String, Integer> index, String name) {
        Integer i = index.get(name);
        if (i == null) {
            throw new IllegalArgumentException("no state slot " + name);
        }
        return i;
    }

    private static Slot slot(Map<String, Slot> slots, String name) {
        Slot s = slots.get(name);
        if (s == null) {
            throw new IllegalArgumentException("no state slot " + name);
        }
        return s;
    }

    private static long slotBytes(Slot s) {
        return s.type().numElements() * elementBytes(s.type());
    }

    private static Map<String, Slot> slots(ProgramManifest manifest) {
        Map<String, Slot> m = new HashMap<>();
        for (Slot s : manifest.state()) {
            m.put(s.name(), s);
        }
        return m;
    }

    /** Bytes of one position of a {@code [Ctx, kvDim]} cache slot. */
    private static long rowBytes(Slot s) {
        TensorType t = s.type();
        return t.numElements() / t.dim(0) * elementBytes(t);
    }

    private static long elementBytes(TensorType t) {
        return com.qxotic.jinfer.stablehlo.runtime.HostData.byteSize(t.elementType());
    }
}
