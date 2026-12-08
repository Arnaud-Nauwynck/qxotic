package com.qxotic.jinfer.stablehlo.models.maple;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.maple.Maple;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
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
 * Exports Maple ({@code Maple.forward}) as StableHLO, with the calling contract of {@link
 * LlmProgram}: per layer pre-norm GQA attention (per-head Q/K RMS-norm; NeoX RoPE on {@code
 * ropeDimension} of each head, only on the sliding layers; the batch's own K/V in f32; a window of
 * {@code slidingWindow} on the sliding layers) and a MoE block (router softmax over all experts,
 * top-k, the k weights scaled by {@code expertWeightsScale / Σ}; experts with SwiGLU clamped at
 * {@code swigluClamp[layer]}); final RMS-norm and the output head.
 *
 * <p>KV caches: f16, a ring of {@code min(Ctx, W)} rows on the sliding layers (slot {@code pos mod
 * W}, as the Java model keeps them; {@code Options.withLinearCaches()} for linear ones), {@code
 * [Ctx, kvDim]} on the others. Same layout as the Java state, so checkpoints interoperate with
 * {@code MapleCheckpointCodec} through {@code KvCheckpoints} (one row per position per layer).
 */
public final class MapleHloExporter {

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

    private final Maple.Configuration c;
    private final Options options;
    private final int qDim, kvDim;

    private MapleHloExporter(Maple.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.qDim = c.numberOfHeads() * c.headSize();
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
    }

    /** The program and its manifest. */
    public static ExportedModel export(Maple.Configuration c, Options options) {
        MapleHloExporter e = new MapleHloExporter(c, options);
        return LlmProgram.export(
                "maple",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), e = c.expertCount(), fe = c.expertFeedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "attn_q.weight", qDim, dim));
            s.add(slot(p + "attn_k.weight", kvDim, dim));
            s.add(slot(p + "attn_v.weight", kvDim, dim));
            s.add(slot(p + "attn_q_norm.weight", c.headSize()));
            s.add(slot(p + "attn_k_norm.weight", c.headSize()));
            s.add(slot(p + "attn_output.weight", dim, qDim));
            s.add(slot(p + "ffn_norm.weight", dim));
            s.add(slot(p + "ffn_gate_inp.weight", e, dim));
            s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
            s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
            s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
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
            long rows = ring(c.slidingMask()[l]) ? c.slidingWindow() : options.contextCapacity();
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
        Value[] cs =
                Rope.cosSin(
                        b,
                        e.positions(),
                        Rope.Tables.of(
                                RoPE.plain(c.ropeDimension(), c.ropeTheta()),
                                c.ropeDimension() / 2));
        Value x = w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            x = b.add(x, attention(e, p, h, cs, c.slidingMask()[l]));
            h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), eps);
            Moe.Routing r = Moe.route(b, h, w.get(p + "ffn_gate_inp.weight"), c.expertUsedCount());
            if (c.expertWeightsScale() != 1f) {
                r = new Moe.Routing(b.mulScalar(r.weights(), c.expertWeightsScale()), r.experts());
            }
            x =
                    b.add(
                            x,
                            Moe.experts(
                                    b,
                                    options.moe(),
                                    h,
                                    r,
                                    w.experts(p + "ffn_gate_exps.weight"),
                                    w.experts(p + "ffn_up_exps.weight"),
                                    w.experts(p + "ffn_down_exps.weight"),
                                    Moe.clampedSwiglu(c.swigluClamp()[l])));
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return w.linear("output.weight", last);
    }

    private Value attention(LlmProgram.Entry e, String p, Value h, Value[] cs, boolean sliding) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), heads = c.numberOfHeads(), kvHeads = c.numberOfKeyValueHeads();
        int hd = c.headSize();
        float eps = c.rmsNormEps();
        Value q = b.reshape(w.linear(p + "attn_q.weight", h), rows, heads, hd);
        Value k = b.reshape(w.linear(p + "attn_k.weight", h), rows, kvHeads, hd);
        Value v = w.linear(p + "attn_v.weight", h);
        q = Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps);
        k = Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps);
        if (sliding) { // the full-attention layers carry no position encoding
            q = Rope.neox(b, q, cs[0], cs[1]);
            k = Rope.neox(b, k, cs[0], cs[1]);
        }
        Attention.Spec spec = Attention.Spec.causal(heads, kvHeads, hd).withBatchKvF32();
        if (sliding) {
            spec = spec.withWindow(c.slidingWindow());
        }
        if (ring(sliding)) {
            spec = spec.withRing();
        }
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        b,
                        spec,
                        b.reshape(q, rows, qDim),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        e.pos(),
                        e.count());
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        return w.linear(p + "attn_output.weight", r.output());
    }
}
