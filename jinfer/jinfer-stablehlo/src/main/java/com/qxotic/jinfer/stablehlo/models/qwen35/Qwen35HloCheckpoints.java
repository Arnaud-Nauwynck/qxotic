package com.qxotic.jinfer.stablehlo.models.qwen35;

import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints.Part;
import com.qxotic.jinfer.stablehlo.program.StateCheckpoints;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;

/**
 * Plan §8.4: checkpoints of an {@link HloRunner} running a {@link Qwen35HloExporter} program, in
 * the byte layout of jinfer's own Qwen3.5 checkpoint codec ({@code Qwen35.checkpointCodec()}), so a
 * checkpoint moves either way between the Java model and any backend: prefill on XLA and continue
 * in Java, or restore a prompt cache entry into a runner.
 *
 * <p>Layout for a span {@code [from, to)}: for each full-attention layer, its K rows then its V
 * rows {@code [from, to)} (f16); for each Gated DeltaNet layer, its recurrent state then its conv
 * state (f32); with an MTP layer, the MTP hidden row (f32); the M-RoPE delta (i32).
 *
 * <p>A program with the MTP layer ({@code Qwen35HloExporter.Options.withMtp}) carries its rows and
 * hidden row like the Java model; one without it (the trunk only) captures zeros for them and skips
 * them on restore. A program with media entries ({@code Qwen35HloExporter.Options.withMedia}) holds
 * the M-RoPE delta ({@code rope_delta}); one without them captures a 0 delta and refuses to restore
 * a non-zero one (positions shifted by media, which that program does not model).
 */
public final class Qwen35HloCheckpoints implements StateCheckpoints {

    private final Qwen35.Configuration c;
    private final int kvDim, recurrentFloats, convFloats, storedLayers;
    private final boolean mtp, mtpExported, ropeDeltaExported;
    private final KvCheckpoints layout;

    /** For a program of the trunk only. */
    public Qwen35HloCheckpoints(Qwen35.Configuration c) {
        this(c, false);
    }

    /** {@code mtpExported}: the program has the MTP layer's state slots. */
    public Qwen35HloCheckpoints(Qwen35.Configuration c, boolean mtpExported) {
        this(c, mtpExported, false);
    }

    /**
     * {@code mtpExported}: the program has the MTP layer's state slots; {@code ropeDeltaExported}:
     * its M-RoPE delta slot (media entries).
     */
    public Qwen35HloCheckpoints(
            Qwen35.Configuration c, boolean mtpExported, boolean ropeDeltaExported) {
        this.c = c;
        this.ropeDeltaExported = ropeDeltaExported;
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
        int headVDim = c.ssmInnerSize() / c.ssmTimeStepRank();
        int convChannels = c.ssmInnerSize() + 2 * c.ssmGroupCount() * c.ssmStateSize();
        this.recurrentFloats = c.ssmTimeStepRank() * headVDim * headVDim;
        this.convFloats = Math.max(c.ssmConvKernel() - 1, 0) * convChannels;
        this.storedLayers = c.numberOfLayers() + c.nextnPredictLayers();
        this.mtp = c.nextnPredictLayers() == 1;
        this.mtpExported = mtp && mtpExported;
        this.layout = layoutOf();
    }

    /** Bytes of a checkpoint spanning {@code positions} (as the Java codec's {@code byteSize}). */
    public long byteSize(int positions) {
        long perPosition = 0, residue = 0;
        for (int l = 0; l < storedLayers; l++) {
            if (c.isFullAttention()[l]) {
                perPosition += 2L * Short.BYTES * kvDim;
            } else {
                residue += (long) (recurrentFloats + convFloats) * Float.BYTES;
            }
        }
        if (mtp) {
            residue += (long) c.embeddingLength() * Float.BYTES;
        }
        return Math.addExact(Math.multiplyExact(positions, perPosition), residue + Integer.BYTES);
    }

    /** {@link #byteSize(int)}: the layout depends on the configuration only. */
    @Override
    public long byteSize(HloRunner runner, int positions) {
        return byteSize(positions);
    }

    /** Captures {@code [from, to)} from {@code runner}, positioned at {@code to}. */
    @Override
    public void capture(HloRunner runner, int from, int to, MemorySegment blob) {
        layout.capture(runner, from, to, blob);
    }

    /**
     * Restores {@code [from, to)} into {@code runner} without moving it: pair with {@link
     * HloRunner#resumeAt}.
     */
    @Override
    public void restore(HloRunner runner, int from, int to, MemorySegment blob) {
        layout.restore(runner, from, to, blob);
    }

    /** The layout as data (what a {@code ProgramPackage} saves). */
    public KvCheckpoints layout() {
        return layout;
    }

    private KvCheckpoints layoutOf() {
        long rowBytes = (long) kvDim * Short.BYTES;
        List<Part> parts = new ArrayList<>();
        for (int l = 0; l < storedLayers; l++) {
            if (!c.isFullAttention()[l]) {
                continue;
            }
            for (String cache : new String[] {"key_cache", "value_cache"}) {
                parts.add(
                        l >= c.numberOfLayers() && !mtpExported
                                ? new Part.ZeroRows(rowBytes)
                                : new Part.Rows("blk." + l + "." + cache));
            }
        }
        for (int l = 0; l < storedLayers; l++) {
            if (c.isFullAttention()[l]) {
                continue;
            }
            for (String name : new String[] {"recurrent_state", "conv_state"}) {
                long bytes =
                        (long) (name.equals("conv_state") ? convFloats : recurrentFloats)
                                * Float.BYTES;
                parts.add(
                        l >= c.numberOfLayers()
                                ? new Part.Zeros(bytes, false, "an MTP state")
                                : new Part.Whole("blk." + l + "." + name));
            }
        }
        if (mtpExported) {
            parts.add(new Part.Whole(Qwen35HloExporter.MTP_HIDDEN));
        } else if (mtp) {
            parts.add(
                    new Part.Zeros(
                            (long) c.embeddingLength() * Float.BYTES, false, "an MTP hidden row"));
        }
        parts.add(
                ropeDeltaExported
                        ? new Part.Whole(Qwen35HloExporter.ROPE_DELTA)
                        : new Part.Zeros(Integer.BYTES, true, "an M-RoPE delta (media positions)"));
        return KvCheckpoints.of(parts);
    }
}
