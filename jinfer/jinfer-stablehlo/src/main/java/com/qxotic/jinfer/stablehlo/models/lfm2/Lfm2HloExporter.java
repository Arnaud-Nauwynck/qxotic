package com.qxotic.jinfer.stablehlo.models.lfm2;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.lfm2.Lfm2;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Ffn;
import com.qxotic.jinfer.stablehlo.nn.Moe;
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
 * Exports LFM2 / LFM2-MoE ({@code Lfm2.forward} for one causal sequence) as StableHLO, with the
 * calling contract of {@link LlmProgram}. Each layer is either
 *
 * <ul>
 *   <li>a gated short conv (no KV heads): RMS-norm, {@code in_proj} to {@code B | C | x}, {@code C
 *       · conv(B · x)} with a {@code [K−1, D]} f32 rolling state, {@code out_proj};
 *   <li>or GQA attention: per-head Q/K RMS-norm, NeoX RoPE (plain), the batch's own K/V in f32, an
 *       f16 linear cache; a missing {@code attn_v} reuses the K projection (before its norm);
 * </ul>
 *
 * then (attention only) an optional post-norm, and a dense SwiGLU FFN (per-layer width) or, from
 * {@code leadingDenseBlockCount} on, a top-k MoE (softmax or sigmoid gating, an optional
 * selection-only bias, renormalized weights, SwiGLU experts), with an optional post-norm. Final
 * RMS-norm ({@code output_norm} or {@code token_embd_norm}), the head, and {@code cap · tanh(x /
 * cap)} when the model soft-caps its logits.
 *
 * <p>State, in layer order: {@code blk.l.key_cache} / {@code value_cache} ({@code [Ctx, kvDim]}
 * f16) on attention layers, {@code blk.l.conv_state} ({@code [K−1, D]} f32) on conv layers: the
 * Java state's buffers, so {@link #checkpoints} moves checkpoints either way with {@code
 * Lfm2CheckpointCodec}'s layout.
 *
 * <p>Media rows ({@link Options#withMedia}): {@code embed_N} entries read the vision tower's rows
 * as {@code Lfm2.forwardEmbeddings}; an image block ({@code bidirectional}) attends as one group
 * (every row sees the whole block, the cache causally), as {@code
 * FlashAttention.slidingWindowPrefill} with {@code bidir}; the conv layers stay causal. The tower
 * stays on the Java side.
 *
 * <p>Not exported: the bidirectional embedding / ColBERT checkpoints ({@code attention.causal =
 * false}). The Java model's lazy tail (a batch read at its last row finishes its last rows apart,
 * reading the batch's earlier keys back from the f16 cache) is not reproduced: the program attends
 * the batch's own K/V in f32, a difference below float noise.
 */
public final class Lfm2HloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code moe}: how experts are evaluated; {@code tensors}: the checkpoint's tensor
     * names, which decide the optional weights ({@code attn_v}, post-norms, {@code exp_probs_b},
     * the final norm's name); {@code null}: {@code attn_v} on every attention layer, no other
     * optional weight, {@code token_embd_norm}.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            Moe.Impl moe,
            Set<String> tensors,
            int[] embedRows) {
        public Options(int contextCapacity, int... rowCounts) {
            this(
                    contextCapacity,
                    rowCounts,
                    FloatType.F32,
                    Map.of(),
                    Moe.Impl.AUTO,
                    null,
                    new int[0]);
        }

        public Options {
            formats = Map.copyOf(formats);
            rowCounts = rowCounts.clone();
            embedRows = embedRows.clone();
            tensors = tensors == null ? null : Set.copyOf(tensors);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, moe, tensors, embedRows);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(
                    contextCapacity, rowCounts, weightType, formats, moe, tensors, embedRows);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(
                    contextCapacity, rowCounts, weightType, formats, impl, tensors, embedRows);
        }

        public Options withTensors(Set<String> names) {
            return new Options(
                    contextCapacity, rowCounts, weightType, formats, moe, names, embedRows);
        }

        /**
         * Padded {@code embed_N} entries, one per {@code N}: the vision tower's rows ({@code
         * Batch.Input.Embeddings}, {@code [N, embeddingLength]} f32) in place of token embeddings,
         * as {@code Lfm2.forwardEmbeddings}, with the {@code block} flag: an image block ({@code
         * bidirectional}) attends as one group.
         */
        public Options withMedia(int... embedRows) {
            return new Options(
                    contextCapacity, rowCounts, weightType, formats, moe, tensors, embedRows);
        }

        /** Whether the program reads media rows ({@link #withMedia}). */
        public boolean media() {
            return embedRows.length > 0;
        }

        public Quant.Format format(String name) {
            if (isF32(name)) {
                return Quant.Format.F32;
            }
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /** Norms, conv taps and the selection bias: f32 in the checkpoint ({@code requireF32}). */
    static boolean isF32(String name) {
        return name.endsWith(".bias")
                || name.endsWith("norm.weight")
                || name.endsWith("shortconv.conv.weight");
    }

    private final Lfm2.Configuration c;
    private final Options options;

    private Lfm2HloExporter(Lfm2.Configuration c, Options options) {
        if (!c.causalAttention()) {
            throw new UnsupportedOperationException(
                    "LFM2 embedding checkpoints (attention.causal = false) are not exported");
        }
        if (c.shortConvLCache() < 2) {
            throw new UnsupportedOperationException(
                    "short conv of " + c.shortConvLCache() + " taps has no state");
        }
        this.c = c;
        this.options = options;
    }

    /** The program and its manifest. */
    public static ExportedModel export(Lfm2.Configuration c, Options options) {
        Lfm2HloExporter e = new Lfm2HloExporter(c, options);
        return LlmProgram.export(
                c.isMoE() ? "lfm2moe" : "lfm2",
                options.contextCapacity(),
                new LlmProgram.Entries(
                        options.rowCounts(),
                        new int[0],
                        new int[0],
                        options.embedRows(),
                        c.embeddingLength(),
                        0,
                        options.media()),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body,
                null);
    }

    /**
     * Checkpoints in {@code Lfm2CheckpointCodec}'s layout: each attention layer's K then V rows,
     * then each conv layer's state.
     */
    public static KvCheckpoints checkpoints(Lfm2.Configuration c) {
        List<String> attention = new ArrayList<>();
        List<String> conv = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            if (c.isRecurrentLayer(l)) {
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

    private boolean hasValue(String p) {
        return options.tensors() == null || has(p + "attn_v.weight");
    }

    private String finalNorm() {
        return has("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight";
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private Slot f32(String name, long... dims) {
        return slot(name, dims); // isF32: an f32 slot whatever the weight type
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), hd = c.headSize(), q = c.queryDim();
        int e = c.expertCount(), fe = c.expertFeedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(f32(finalNorm(), dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(f32(p + "attn_norm.weight", dim));
            if (c.isRecurrentLayer(l)) {
                s.add(f32(p + "shortconv.conv.weight", dim, c.shortConvLCache()));
                s.add(slot(p + "shortconv.in_proj.weight", 3L * dim, dim));
                s.add(slot(p + "shortconv.out_proj.weight", dim, dim));
            } else {
                int kv = c.kvDim(l);
                s.add(slot(p + "attn_q.weight", q, dim));
                s.add(slot(p + "attn_k.weight", kv, dim));
                if (hasValue(p)) {
                    s.add(slot(p + "attn_v.weight", kv, dim));
                }
                s.add(slot(p + "attn_output.weight", dim, q));
                s.add(f32(p + "attn_q_norm.weight", hd));
                s.add(f32(p + "attn_k_norm.weight", hd));
            }
            if (!c.isRecurrentLayer(l) && has(p + "post_attention_norm.weight")) {
                s.add(f32(p + "post_attention_norm.weight", dim));
            }
            s.add(f32(p + "ffn_norm.weight", dim));
            if (c.isMoELayer(l)) {
                s.add(slot(p + "ffn_gate_inp.weight", e, dim));
                if (has(p + "exp_probs_b.bias")) {
                    s.add(f32(p + "exp_probs_b.bias", e));
                }
                s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
            } else {
                int f = c.feedForwardLength()[l];
                s.add(slot(p + "ffn_gate.weight", f, dim));
                s.add(slot(p + "ffn_up.weight", f, dim));
                s.add(slot(p + "ffn_down.weight", dim, f));
            }
            if (has(p + "post_ffw_norm.weight")) {
                s.add(f32(p + "post_ffw_norm.weight", dim));
            }
        }
        return s;
    }

    /** {@code Lfm2.State}'s carried buffers, in layer order. */
    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isRecurrentLayer(l)) {
                s.add(
                        new Slot(
                                p + "conv_state",
                                TensorType.of(
                                        FloatType.F32,
                                        c.shortConvLCache() - 1,
                                        c.embeddingLength())));
            } else {
                TensorType cache =
                        TensorType.of(FloatType.F16, options.contextCapacity(), c.kvDim(l));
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
        Value[] cs =
                Rope.cosSin(
                        b,
                        e.positions(),
                        Rope.Tables.of(RoPE.plain(c.headSize(), c.ropeTheta()), c.headSize() / 2));
        // Lfm2.forwardEmbeddings: media rows in place of the token embeddings, as they are
        Value x = e.embedding() ? e.embeddings() : w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            // the post-attention norm follows attention only, never a conv mixer
            Value mixed =
                    c.isRecurrentLayer(l)
                            ? shortConv(e, p, h)
                            : postNorm(
                                    e, p + "post_attention_norm.weight", attention(e, l, p, h, cs));
            x = b.add(x, mixed);
            h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            Value ffn = c.isMoELayer(l) ? moe(e, p, h) : dense(e, p, h);
            x = b.add(x, postNorm(e, p + "post_ffw_norm.weight", ffn));
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get(finalNorm()), eps);
        Value logits = w.linear("output.weight", last);
        float cap = c.logitSoftcapping();
        return cap > 0f ? b.mulScalar(b.tanh(b.mulScalar(logits, 1.0 / cap)), cap) : logits;
    }

    private Value postNorm(LlmProgram.Entry e, String name, Value x) {
        return has(name) ? Norm.rms(e.b(), x, e.weights().get(name), c.rmsNormEps()) : x;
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

    private Value dense(LlmProgram.Entry e, String p, Value h) {
        WeightValues w = e.weights();
        return Ffn.swiglu(
                e.b(),
                h,
                w.get(p + "ffn_gate.weight"),
                w.get(p + "ffn_up.weight"),
                w.get(p + "ffn_down.weight"));
    }

    private Value moe(LlmProgram.Entry e, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Value logits = w.linear(p + "ffn_gate_inp.weight", h);
        Value probs = c.expertGatingFunc() == 2 ? b.logistic(logits) : Moe.softmax(b, logits);
        String bias = p + "exp_probs_b.bias";
        Moe.Routing r =
                Moe.routeProbs(b, probs, has(bias) ? w.get(bias) : null, c.expertUsedCount());
        return Moe.experts(
                b,
                options.moe(),
                h,
                r,
                w.experts(p + "ffn_gate_exps.weight"),
                w.experts(p + "ffn_up_exps.weight"),
                w.experts(p + "ffn_down_exps.weight"));
    }

    private Value attention(LlmProgram.Entry e, int layer, String p, Value h, Value[] cs) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), heads = c.numberOfHeads();
        int kvHeads = c.numberOfKeyValueHeadsPerLayer()[layer], hd = c.headSize();
        int kvDim = c.kvDim(layer);
        float eps = c.rmsNormEps();
        Value kRaw = w.linear(p + "attn_k.weight", h);
        Value v = hasValue(p) ? w.linear(p + "attn_v.weight", h) : kRaw;
        Value q = b.reshape(w.linear(p + "attn_q.weight", h), rows, heads, hd);
        Value k = b.reshape(kRaw, rows, kvHeads, hd);
        q = Rope.neox(b, Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        Attention.Spec.causal(heads, kvHeads, hd).withBatchKvF32(),
                        b.reshape(q, rows, c.queryDim()),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        e.pos(),
                        e.count(),
                        null,
                        e.bidirectional());
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        return w.linear(p + "attn_output.weight", r.output());
    }
}
