package com.qxotic.jinfer.stablehlo.models.laguna;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.laguna.Laguna;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Activations;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Ffn;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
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

/**
 * Exports Laguna ({@code Laguna.forward}) as StableHLO, with the calling contract of {@link
 * LlmProgram}. Per layer:
 *
 * <ul>
 *   <li>attention with {@code headCount[layer]} query heads: per-head Q/K RMS-norm, NeoX RoPE (YaRN
 *       on full layers, plain on window layers, each with its own rotary width and theta), the
 *       batch's own K/V in f32, a window on the {@code isSwa} layers, each head's output scaled by
 *       {@code softplus(attn_gate · x)};
 *   <li>a dense SwiGLU FFN on the first {@code denseLeadingLayers} layers, else MoE: sigmoid
 *       router, top-k of the probabilities plus a selection-only bias, weights renormalized and
 *       scaled by {@code expertWeightsScale}, SwiGLU experts, plus an ungated shared expert.
 * </ul>
 *
 * <p>KV caches: f16, a ring of {@code min(Ctx, W)} rows on the sliding layers (slot {@code pos mod
 * W}, as the Java model keeps them; {@code Options.withLinearCaches()} for linear ones), {@code
 * [Ctx, kvDim]} on the others. Same layout as the Java state, so checkpoints interoperate with
 * {@code LagunaCheckpointCodec} through {@code KvCheckpoints} (one row per position per layer).
 */
public final class LagunaHloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code moe}: how experts are evaluated.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            Moe.Impl moe,
            boolean ringCaches) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Map.of(), Moe.Impl.AUTO, true);
        }

        public Options {
            formats = Map.copyOf(formats);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, moe, ringCaches);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe, ringCaches);
        }

        /**
         * Linear {@code [Ctx, kvDim]} caches on the sliding layers too (more memory, same logits).
         */
        public Options withLinearCaches() {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe, false);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(contextCapacity, rowCounts, weightType, formats, impl, ringCaches);
        }

        public Quant.Format format(String name) {
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    private final Laguna.Configuration c;
    private final Options options;
    private final int kvDim;

    private LagunaHloExporter(Laguna.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.kvDim = c.keyValueHeadCount() * c.headSize();
    }

    /** The program and its manifest. */
    public static ExportedModel export(Laguna.Configuration c, Options options) {
        LagunaHloExporter e = new LagunaHloExporter(c, options);
        return LlmProgram.export(
                "laguna",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    /** The full layers' schedule, as {@code Laguna.loadWeights} builds it. */
    static RoPE.Schedule fullRope(Laguna.Configuration c) {
        // Laguna stores the final YaRN magnitude; RoPE.yarn applies mscale itself
        float f = c.ropeScalingFactor();
        float mscale = f <= 1f ? 1f : (float) (1.0 + 0.1 * Math.log(f));
        return RoPE.yarn(
                c.ropeDimensionCount(),
                c.ropeTheta(),
                f,
                c.ropeOriginalContext(),
                c.ropeBetaFast(),
                c.ropeBetaSlow(),
                1f,
                c.ropeAttentionFactor() / mscale);
    }

    private int qDim(int layer) {
        return c.headCount()[layer] * c.headSize();
    }

    private boolean moeLayer(int layer) {
        return layer >= c.denseLeadingLayers();
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), e = c.expertCount(), fe = c.expertFeedForwardLength();
        int fs = c.sharedFeedForwardLength(), f = c.feedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            int q = qDim(l);
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "attn_q.weight", q, dim));
            s.add(slot(p + "attn_k.weight", kvDim, dim));
            s.add(slot(p + "attn_v.weight", kvDim, dim));
            s.add(slot(p + "attn_q_norm.weight", c.headSize()));
            s.add(slot(p + "attn_k_norm.weight", c.headSize()));
            s.add(slot(p + "attn_gate.weight", c.headCount()[l], dim));
            s.add(slot(p + "attn_output.weight", dim, q));
            s.add(slot(p + "ffn_norm.weight", dim));
            if (moeLayer(l)) {
                s.add(slot(p + "ffn_gate_inp.weight", e, dim));
                s.add(new Slot(p + "exp_probs_b.bias", TensorType.of(FloatType.F32, e)));
                s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
                s.add(slot(p + "ffn_gate_shexp.weight", fs, dim));
                s.add(slot(p + "ffn_up_shexp.weight", fs, dim));
                s.add(slot(p + "ffn_down_shexp.weight", dim, fs));
            } else {
                s.add(slot(p + "ffn_gate.weight", f, dim));
                s.add(slot(p + "ffn_up.weight", f, dim));
                s.add(slot(p + "ffn_down.weight", dim, f));
            }
        }
        return s;
    }

    /**
     * Sliding layers keep a ring of {@code slidingWindow} rows, as the Java model does ({@code
     * kvCachePositions = min(capacity, W)}, slot {@code pos & (W−1)}), unless linear caches were
     * asked for.
     */
    private boolean ring(boolean sliding) {
        return sliding && options.ringCaches() && c.slidingWindow() < options.contextCapacity();
    }

    /**
     * Per layer, K then V, f16: {@code [W, kvDim]} rings on sliding layers, else {@code [Ctx,
     * kvDim]}.
     */
    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            long rows = ring(c.isSwa()[l]) ? c.slidingWindow() : options.contextCapacity();
            TensorType cache = TensorType.of(FloatType.F16, rows, kvDim);
            s.add(new Slot("blk." + l + ".key_cache", cache));
            s.add(new Slot("blk." + l + ".value_cache", cache));
        }
        return s;
    }

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        Value positions = e.positions();
        Value[] full =
                Rope.cosSin(b, positions, Rope.Tables.of(fullRope(c), c.ropeDimensionCount() / 2));
        Value[] swa =
                c.slidingWindow() > 0
                        ? Rope.cosSin(
                                b,
                                positions,
                                Rope.Tables.of(
                                        RoPE.plain(c.ropeDimensionCountSwa(), c.ropeThetaSwa()),
                                        c.ropeDimensionCountSwa() / 2))
                        : full;
        Value x = w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            boolean window = c.isSwa()[l];
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            x = b.add(x, attention(e, l, p, h, window ? swa : full, window));
            h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            x = b.add(x, moeLayer(l) ? moe(e, p, h) : dense(e, p, h));
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return w.linear("output.weight", last);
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
        Moe.Routing r =
                Moe.routeSigmoid(
                        b,
                        h,
                        w.get(p + "ffn_gate_inp.weight"),
                        w.get(p + "exp_probs_b.bias"),
                        c.expertUsedCount());
        if (c.expertWeightsScale() != 1f) {
            r = new Moe.Routing(b.mulScalar(r.weights(), c.expertWeightsScale()), r.experts());
        }
        Value routed =
                Moe.experts(
                        b,
                        options.moe(),
                        h,
                        r,
                        w.experts(p + "ffn_gate_exps.weight"),
                        w.experts(p + "ffn_up_exps.weight"),
                        w.experts(p + "ffn_down_exps.weight"));
        Value shared =
                Ffn.swiglu(
                        b,
                        h,
                        w.get(p + "ffn_gate_shexp.weight"),
                        w.get(p + "ffn_up_shexp.weight"),
                        w.get(p + "ffn_down_shexp.weight"));
        return b.add(routed, shared);
    }

    private Value attention(
            LlmProgram.Entry e, int layer, String p, Value h, Value[] cs, boolean window) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), heads = c.headCount()[layer], kvHeads = c.keyValueHeadCount();
        int hd = c.headSize();
        float eps = c.rmsNormEps();
        Value q = b.reshape(w.linear(p + "attn_q.weight", h), rows, heads, hd);
        Value k = b.reshape(w.linear(p + "attn_k.weight", h), rows, kvHeads, hd);
        Value v = w.linear(p + "attn_v.weight", h);
        Value gate = Activations.softplus(b, w.linear(p + "attn_gate.weight", h)); // [T, heads]
        q = Rope.neox(b, Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Attention.Spec spec = Attention.Spec.causal(heads, kvHeads, hd).withBatchKvF32();
        if (window) {
            spec = spec.withWindow(c.slidingWindow());
        }
        if (ring(window)) {
            spec = spec.withRing();
        }
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        spec,
                        b.reshape(q, rows, qDim(layer)),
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
        return w.linear(p + "attn_output.weight", b.reshape(gated, rows, qDim(layer)));
    }
}
