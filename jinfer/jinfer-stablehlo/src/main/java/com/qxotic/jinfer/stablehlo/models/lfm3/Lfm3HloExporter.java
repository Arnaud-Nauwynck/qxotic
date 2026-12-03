package com.qxotic.jinfer.stablehlo.models.lfm3;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.lfm3.Lfm3;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.nn.ShortConv;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.LlmProgram;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Exports LFM3's causal text backbone ({@code Lfm3.forward} for one sequence) as StableHLO, with
 * the calling contract of {@link LlmProgram}. Each layer is either
 *
 * <ul>
 *   <li>a gated short conv (no KV heads): {@code in_proj} to {@code B | C | x}, {@code C · conv(B ·
 *       x)} with a {@code [K−1, D]} f32 rolling state, {@code out_proj};
 *   <li>or GQA attention: per-head Q/K RMS-norm, NeoX RoPE (the full layers' schedule, with its
 *       frequency factors, or the sliding layers' plain one), the batch's own K/V in f32, a window
 *       on the sliding layers, each head's output scaled by {@code sigmoid(attn_gate · x)};
 * </ul>
 *
 * each followed by an optional post-norm, then a SwiGLU FFN whose gate projection and output are
 * scaled by the checkpoint's {@code ffn_gate.scale} and {@code ffn_up.scale · ffn_down.scale} when
 * it has them, with an optional post-norm. Final RMS-norm and the head.
 *
 * <p>State, in layer order: {@code blk.l.key_cache} / {@code value_cache} f16 on attention layers
 * ({@code [Ctx, kvDim]}, or a ring of {@code W} rows on sliding layers, slot {@code pos mod W}, as
 * the Java state keeps them; {@code Options.withLinearCaches()} for linear ones), {@code
 * blk.l.conv_state} ({@code [K−1, D]} f32) on conv layers. {@link #checkpoints} moves checkpoints
 * either way with {@code Lfm3CheckpointCodec}'s layout.
 *
 * <p>Not exported: two-way (decision) checkpoints ({@code attention.causal = false}), packed
 * prompts. Media rows ({@link Options#withMedia}): {@code embed_N} entries read the towers' rows,
 * causally (the Java model refuses bidirectional blocks); the towers stay on the Java side. As for
 * LFM2, the Java model's lazy tail (the batch's earlier keys read back from the f16 cache) is not
 * reproduced, a difference below float noise.
 */
public final class Lfm3HloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code ropeFull} / {@code ropeSwa}: the schedules {@code Lfm3.loadWeights} builds
     * ({@code Weights.ropeFull()}: frequency factors from {@code rope_freqs.weight}), {@code null}
     * for plain ones; {@code tensors}: the checkpoint's tensor names, which decide the optional
     * weights (post-norms, FFN scales), {@code null} for none.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            RoPE.Schedule ropeFull,
            RoPE.Schedule ropeSwa,
            Set<String> tensors,
            boolean ringCaches,
            int[] embedRows) {
        public Options(int contextCapacity, int... rowCounts) {
            this(
                    contextCapacity,
                    rowCounts,
                    FloatType.F32,
                    Map.of(),
                    null,
                    null,
                    null,
                    true,
                    new int[0]);
        }

        public Options {
            formats = Map.copyOf(formats);
            rowCounts = rowCounts.clone();
            embedRows = embedRows.clone();
            tensors = tensors == null ? null : Set.copyOf(tensors);
        }

        public Options withWeightType(ElementType type) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    type,
                    formats,
                    ropeFull,
                    ropeSwa,
                    tensors,
                    ringCaches,
                    embedRows);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    ropeFull,
                    ropeSwa,
                    tensors,
                    ringCaches,
                    embedRows);
        }

        public Options withRope(RoPE.Schedule full, RoPE.Schedule swa) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    full,
                    swa,
                    tensors,
                    ringCaches,
                    embedRows);
        }

        public Options withTensors(Set<String> names) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    ropeFull,
                    ropeSwa,
                    names,
                    ringCaches,
                    embedRows);
        }

        /**
         * Linear {@code [Ctx, kvDim]} caches on the sliding layers too (more memory, same logits).
         */
        public Options withLinearCaches() {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    ropeFull,
                    ropeSwa,
                    tensors,
                    false,
                    embedRows);
        }

        /**
         * Padded {@code embed_N} entries, one per {@code N}: the towers' rows ({@code
         * Batch.Input.Embeddings}, {@code [N, embeddingLength]} f32) in place of token embeddings,
         * read causally as the Java model does (it refuses bidirectional blocks; the program has no
         * {@code block} flag and may split them).
         */
        public Options withMedia(int... embedRows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    ropeFull,
                    ropeSwa,
                    tensors,
                    ringCaches,
                    embedRows);
        }

        public Quant.Format format(String name) {
            if (isF32(name)) {
                return Quant.Format.F32;
            }
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /** Norms, conv taps and FFN scales: f32 in the checkpoint ({@code requireF32}). */
    static boolean isF32(String name) {
        return name.endsWith("norm.weight")
                || name.endsWith(".scale")
                || name.endsWith("shortconv.conv.weight");
    }

    private final Lfm3.Configuration c;
    private final Options options;

    private Lfm3HloExporter(Lfm3.Configuration c, Options options) {
        if (!c.causalAttention()) {
            throw new UnsupportedOperationException(
                    "LFM3 two-way checkpoints (attention.causal = false) are not exported");
        }
        this.c = c;
        this.options = options;
    }

    /** The program and its manifest. */
    public static ExportedModel export(Lfm3.Configuration c, Options options) {
        Lfm3HloExporter e = new Lfm3HloExporter(c, options);
        return LlmProgram.export(
                "lfm3",
                options.contextCapacity(),
                new LlmProgram.Entries(
                        options.rowCounts(),
                        new int[0],
                        new int[0],
                        options.embedRows(),
                        c.embeddingLength(),
                        0),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body,
                null);
    }

    /**
     * Checkpoints in {@code Lfm3CheckpointCodec}'s layout: each attention layer's K then V rows
     * (through the ring on sliding layers), then each conv layer's state.
     */
    public static KvCheckpoints checkpoints(Lfm3.Configuration c) {
        List<String> attention = new ArrayList<>();
        List<String> conv = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            if (c.isShortConv(l)) {
                conv.add("blk." + l + ".conv_state");
            } else {
                attention.add("blk." + l + ".");
            }
        }
        return new KvCheckpoints(attention, conv);
    }

    private boolean has(String name) {
        return options.tensors() != null && options.tensors().contains(name);
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), hd = c.headSize(), q = c.queryDim();
        int f = c.feedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            if (c.isShortConv(l)) {
                s.add(slot(p + "shortconv.conv.weight", dim, c.shortConvLCache()));
                s.add(slot(p + "shortconv.in_proj.weight", 3L * dim, dim));
                s.add(slot(p + "shortconv.out_proj.weight", dim, dim));
            } else {
                int kv = c.kvDim(l);
                s.add(slot(p + "attn_q.weight", q, dim));
                s.add(slot(p + "attn_k.weight", kv, dim));
                s.add(slot(p + "attn_v.weight", kv, dim));
                s.add(slot(p + "attn_output.weight", dim, q));
                s.add(slot(p + "attn_gate.weight", c.numberOfHeads(), dim));
                s.add(slot(p + "attn_q_norm.weight", hd));
                s.add(slot(p + "attn_k_norm.weight", hd));
            }
            if (has(p + "post_attention_norm.weight")) {
                s.add(slot(p + "post_attention_norm.weight", dim));
            }
            s.add(slot(p + "ffn_norm.weight", dim));
            s.add(slot(p + "ffn_gate.weight", f, dim));
            s.add(slot(p + "ffn_up.weight", f, dim));
            s.add(slot(p + "ffn_down.weight", dim, f));
            for (String scale : new String[] {"ffn_gate.scale", "ffn_up.scale", "ffn_down.scale"}) {
                if (has(p + scale)) {
                    s.add(slot(p + scale, 1));
                }
            }
            if (has(p + "post_ffw_norm.weight")) {
                s.add(slot(p + "post_ffw_norm.weight", dim));
            }
        }
        return s;
    }

    /**
     * Sliding layers keep a ring of {@code slidingWindow} rows, as the Java model does ({@code
     * cachePositions = min(capacity, W)}, slot {@code pos & (W−1)}), unless linear caches were
     * asked for.
     */
    private boolean ring(int layer) {
        return c.isSwa(layer)
                && options.ringCaches()
                && c.slidingWindow() < options.contextCapacity();
    }

    /** {@code Lfm3.State}'s carried buffers, in layer order. */
    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isShortConv(l)) {
                s.add(
                        new Slot(
                                p + "conv_state",
                                TensorType.of(
                                        FloatType.F32,
                                        c.shortConvLCache() - 1,
                                        c.embeddingLength())));
            } else {
                long rows = ring(l) ? c.slidingWindow() : options.contextCapacity();
                TensorType cache = TensorType.of(FloatType.F16, rows, c.kvDim(l));
                s.add(new Slot(p + "key_cache", cache));
                s.add(new Slot(p + "value_cache", cache));
            }
        }
        return s;
    }

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        int hd = c.headSize();
        RoPE.Schedule full =
                options.ropeFull() != null ? options.ropeFull() : RoPE.plain(hd, c.ropeTheta());
        RoPE.Schedule swa =
                options.ropeSwa() != null ? options.ropeSwa() : RoPE.plain(hd, c.ropeThetaSwa());
        Value positions = e.positions();
        Value[] csFull = Rope.cosSin(b, positions, Rope.Tables.of(full, hd / 2));
        Value[] csSwa = Rope.cosSin(b, positions, Rope.Tables.of(swa, hd / 2));
        // Lfm3.forward on embeddings: the rows in place of the token embeddings, as they are
        Value x = e.embedding() ? e.embeddings() : w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            Value mixed =
                    c.isShortConv(l)
                            ? shortConv(e, p, h)
                            : attention(e, l, p, h, c.isSwa(l) ? csSwa : csFull);
            x = b.add(x, postNorm(e, p + "post_attention_norm.weight", mixed));
            h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            x = b.add(x, postNorm(e, p + "post_ffw_norm.weight", ffn(e, p, h)));
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return w.linear("output.weight", last);
    }

    private Value postNorm(LlmProgram.Entry e, String name, Value x) {
        return has(name) ? Norm.rms(e.b(), x, e.weights().get(name), c.rmsNormEps()) : x;
    }

    /** {@code x · scale} for a {@code [1]} scale weight. */
    private static Value scaled(HloBuilder b, Value x, Value scale) {
        return b.mul(x, b.broadcastInDim(b.reshape(scale), new long[0], HloBuilder.dims(x)));
    }

    /**
     * SwiGLU with the checkpoint's scales: the gate projection times {@code ffn_gate.scale}, the
     * output times {@code ffn_up.scale · ffn_down.scale} (one product, as the Java model folds it).
     */
    private Value ffn(LlmProgram.Entry e, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Value g = w.linear(p + "ffn_gate.weight", h);
        if (has(p + "ffn_gate.scale")) {
            g = scaled(b, g, w.get(p + "ffn_gate.scale"));
        }
        Value u = w.linear(p + "ffn_up.weight", h);
        Value out = w.linear(p + "ffn_down.weight", b.mul(b.silu(g), u));
        Value scale = null;
        for (String name : new String[] {"ffn_up.scale", "ffn_down.scale"}) {
            if (has(p + name)) {
                Value s = w.get(p + name);
                scale = scale == null ? s : b.mul(scale, s);
            }
        }
        return scale == null ? out : scaled(b, out, scale);
    }

    private Value shortConv(LlmProgram.Entry e, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Map<String, Value> state = e.state();
        Value[] r =
                ShortConv.gated(
                        b,
                        w.linear(p + "shortconv.in_proj.weight", h),
                        w.get(p + "shortconv.conv.weight"),
                        state.get(p + "conv_state"),
                        e.count());
        state.put(p + "conv_state", r[1]);
        return w.linear(p + "shortconv.out_proj.weight", r[0]);
    }

    private Value attention(LlmProgram.Entry e, int layer, String p, Value h, Value[] cs) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), heads = c.numberOfHeads(), kvHeads = c.kvHeads()[layer];
        int hd = c.headSize(), kvDim = c.kvDim(layer);
        float eps = c.rmsNormEps();
        Value q = b.reshape(w.linear(p + "attn_q.weight", h), rows, heads, hd);
        Value k = b.reshape(w.linear(p + "attn_k.weight", h), rows, kvHeads, hd);
        Value v = w.linear(p + "attn_v.weight", h);
        Value gate = b.logistic(w.linear(p + "attn_gate.weight", h)); // [T, heads]
        q = Rope.neox(b, Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Attention.Spec spec = Attention.Spec.causal(heads, kvHeads, hd).withBatchKvF32();
        if (c.isSwa(layer)) {
            spec = spec.withWindow(c.slidingWindow());
        }
        if (ring(layer)) {
            spec = spec.withRing();
        }
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        spec,
                        b.reshape(q, rows, c.queryDim()),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        e.pos(),
                        e.count());
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        long[] heads3 = {rows, heads, hd};
        Value gated =
                b.mul(
                        b.reshape(r.output(), heads3),
                        b.broadcastInDim(gate, new long[] {0, 1}, heads3));
        return w.linear(p + "attn_output.weight", b.reshape(gated, rows, c.queryDim()));
    }
}
