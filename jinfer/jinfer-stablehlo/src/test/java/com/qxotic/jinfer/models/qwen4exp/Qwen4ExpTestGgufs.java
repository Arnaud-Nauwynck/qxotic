package com.qxotic.jinfer.models.qwen4exp;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;

/**
 * Tiny Qwen4 checkpoints as GGUF files, for tests outside this package (the tools): the trunk and
 * its {@code mtp-*.gguf} draft sidecar, as published (the sidecar's head and embedding under their
 * own GGUF names, its header one block longer).
 */
public final class Qwen4ExpTestGgufs {

    private static final String P = "qwen4exp.";

    private Qwen4ExpTestGgufs() {}

    /** The tiny header of the parity tests (8 layers, 2 QSA, PLE, 64-bit hash multipliers). */
    public static Builder metadata() {
        return Qwen4ExpHloParityTest.metadata();
    }

    /** {@code metadata} read as the Java model reads it, vocabulary 64. */
    public static Qwen4Exp.Configuration config(Builder metadata) {
        return Qwen4Exp.readConfiguration(metadata.build(), 64);
    }

    /**
     * Random tensors for {@code exported}'s weight slots plus the QSA indexer weights the Java
     * model loads ({@code mtpIndexed}: the draft block's too).
     */
    public static Map<String, MemoryView<MemorySegment>> tensors(
            Qwen4Exp.Configuration c, ExportedModel exported, boolean mtpIndexed, Arena arena) {
        return Qwen4ExpHloParityTest.checkpoint(c, exported, mtpIndexed, arena).tensors();
    }

    /** Rows past the PLE head ranges in the written table (the real GGUF pads its table). */
    public static final int PLE_PADDING_ROWS = 3;

    /**
     * The trunk's GGUF: {@code metadata} and every tensor but the sidecar's; the PLE table gets
     * {@link #PLE_PADDING_ROWS} rows of 7 past the head ranges, as llama.cpp's converter may pad it
     * (the Java model and the export accept a longer table, nothing indexes those rows).
     */
    public static void writeTrunk(
            Builder metadata,
            Qwen4Exp.Configuration c,
            Map<String, MemoryView<MemorySegment>> tensors,
            Path file)
            throws IOException {
        String draft = "blk." + c.numberOfLayers() + ".";
        Map<String, MemoryView<MemorySegment>> out = new TreeMap<>();
        tensors.forEach(
                (name, v) -> {
                    if (!name.startsWith(draft) && !name.startsWith("mtp:")) {
                        out.put(name, v);
                    }
                });
        write(metadata.clone(), out, file);
    }

    /**
     * The sidecar: the trunk's header with one more block ({@code nextn}, QSA when {@code
     * indexed}), and the draft block's tensors ({@code mtp:} slots back to {@code token_embd} /
     * {@code output}).
     */
    public static void writeSidecar(
            Builder metadata,
            Qwen4Exp.Configuration c,
            boolean indexed,
            Map<String, MemoryView<MemorySegment>> tensors,
            Path file)
            throws IOException {
        int n = c.numberOfLayers();
        boolean[] recurrent = Arrays.copyOf(c.isRecurrent(), n + 1);
        int[] ratios = Arrays.copyOf(c.compressRatios(), n + 1);
        ratios[n] = indexed ? c.poolSize() : 0;
        Builder b =
                metadata.clone()
                        .putInteger(P + "block_count", n + 1)
                        .putInteger(P + "nextn_predict_layers", 1)
                        .putArrayOfBoolean(P + "attention.recurrent_layers", recurrent)
                        .putArrayOfInteger(P + "attention.compress_ratios", ratios);
        Map<String, MemoryView<MemorySegment>> out = new TreeMap<>();
        tensors.forEach(
                (name, v) -> {
                    if (name.startsWith("blk." + n + ".")) {
                        out.put(name, v);
                    } else if (name.startsWith("mtp:")) {
                        out.put(name.substring(4), v);
                    }
                });
        write(b, out, file);
    }

    /** {@code tensors} as F32 under {@code b}'s header. */
    private static void write(Builder b, Map<String, MemoryView<MemorySegment>> tensors, Path file)
            throws IOException {
        Map<String, float[]> values = new LinkedHashMap<>();
        long offset = 0;
        long[] offsets = new long[tensors.size()];
        int k = 0;
        for (Map.Entry<String, MemoryView<MemorySegment>> e : tensors.entrySet()) {
            long[] d = e.getValue().shape().toArray();
            long[] ggufDims = new long[d.length];
            for (int i = 0; i < d.length; i++) {
                ggufDims[i] = d[d.length - 1 - i]; // innermost first
            }
            float[] v = Views.toFloatArray(e.getValue(), e.getKey());
            if (e.getKey().equals("per_layer_token_embd.weight") && d.length == 2) {
                v = java.util.Arrays.copyOf(v, v.length + PLE_PADDING_ROWS * (int) d[1]);
                java.util.Arrays.fill(v, v.length - PLE_PADDING_ROWS * (int) d[1], v.length, 7f);
                ggufDims[1] += PLE_PADDING_ROWS;
            }
            values.put(e.getKey(), v);
            b.putTensor(TensorEntry.create(e.getKey(), ggufDims, GGMLType.F32, offset));
            offsets[k++] = offset;
            offset += (v.length * 4L + 31) / 32 * 32;
        }
        GGUF.write(b.build(), file);
        long base = GGUF.read(file).getTensorDataOffset();
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
            k = 0;
            for (float[] v : values.values()) {
                ByteBuffer buf = ByteBuffer.allocate(v.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                buf.asFloatBuffer().put(v);
                long at = base + offsets[k++];
                while (buf.hasRemaining()) {
                    at += ch.write(buf, at);
                }
            }
        }
    }
}
