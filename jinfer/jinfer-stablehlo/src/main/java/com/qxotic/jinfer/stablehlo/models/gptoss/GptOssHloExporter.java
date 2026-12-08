package com.qxotic.jinfer.stablehlo.models.gptoss;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.gptoss.GptOss;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Linear;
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
 * Exports gpt-oss ({@code GptOss.forward}) as StableHLO, with the calling contract of {@link
 * LlmProgram}: per layer pre-norm GQA attention (Q/K/V/output biases; NeoX YaRN RoPE on the whole
 * head; per-head attention sinks; a window of {@code slidingWindow} on the sliding layers) and a
 * MoE block (router with bias, top-k of the raw logits, softmax over the k, × {@code
 * expertWeightsScale}; experts with biases and the clamped SwiGLU {@code x·σ(1.702x)·(y+1)}); final
 * RMS-norm and the output head.
 *
 * <p>Layers 0..L−2 attend the batch's own K/V in f32 ({@code batchK / batchV}); the last layer is
 * {@code GptOss}'s lazy tail, which writes every row's K/V and then attends only the output row
 * from the cache.
 *
 * <p>KV caches: f16, a ring of {@code min(Ctx, W)} rows on the sliding layers (slot {@code pos mod
 * W}, as the Java model keeps them; {@code Options.withLinearCaches()} for linear ones), {@code
 * [Ctx, kvDim]} on the others. Same layout as the Java state, so checkpoints interoperate with
 * {@code GptOssCheckpointCodec} through {@code KvCheckpoints} (one row per position per layer).
 */
public final class GptOssHloExporter {

    /** As for every exporter; {@code moe}: how experts are evaluated. */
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
            if (isF32(name)) {
                return Quant.Format.F32;
            }
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /** Biases, norms and sinks: f32 in the checkpoint ({@code requireF32}). */
    static boolean isF32(String name) {
        return name.endsWith(".bias")
                || name.endsWith("norm.weight")
                || name.endsWith("sinks.weight");
    }

    /** {@code Activations.clampedSwigluMultiply}'s limit. */
    static final float SWIGLU_LIMIT = 7f;

    private final GptOss.Configuration c;
    private final Options options;
    private final int qDim, kvDim;

    private GptOssHloExporter(GptOss.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.qDim = c.numberOfHeads() * c.headSize();
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
    }

    /** The program and its manifest. */
    public static ExportedModel export(GptOss.Configuration c, Options options) {
        GptOssHloExporter e = new GptOssHloExporter(c, options);
        return LlmProgram.export(
                "gpt-oss",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    /** The RoPE schedule, as {@code GptOss.loadWeights} builds it. */
    static RoPE.Schedule rope(GptOss.Configuration c) {
        return RoPE.yarn(
                c.headSize(),
                c.ropeTheta(),
                c.ropeScalingFactor(),
                c.ropeOrigCtx(),
                32f,
                1f,
                1f,
                1f);
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private Slot f32(String name, long... dims) {
        return slot(name, dims); // isF32: an f32 slot whatever the weight type
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), e = c.expertCount(), fe = c.expertFeedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(f32("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(f32(p + "attn_norm.weight", dim));
            s.add(slot(p + "attn_q.weight", qDim, dim));
            s.add(f32(p + "attn_q.bias", qDim));
            s.add(slot(p + "attn_k.weight", kvDim, dim));
            s.add(f32(p + "attn_k.bias", kvDim));
            s.add(slot(p + "attn_v.weight", kvDim, dim));
            s.add(f32(p + "attn_v.bias", kvDim));
            s.add(slot(p + "attn_output.weight", dim, qDim));
            s.add(f32(p + "attn_output.bias", dim));
            s.add(f32(p + "attn_sinks.weight", c.numberOfHeads()));
            s.add(f32(p + "post_attention_norm.weight", dim));
            s.add(slot(p + "ffn_gate_inp.weight", e, dim));
            s.add(f32(p + "ffn_gate_inp.bias", e));
            s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
            s.add(f32(p + "ffn_gate_exps.bias", e, fe));
            s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
            s.add(f32(p + "ffn_up_exps.bias", e, fe));
            s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
            s.add(f32(p + "ffn_down_exps.bias", e, dim));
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
            long rows = ring(c.swaMask()[l]) ? c.slidingWindow() : options.contextCapacity();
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
        Value[] cs = Rope.cosSin(b, e.positions(), Rope.Tables.of(rope(c), c.headSize() / 2));
        Value x = w.rows("token_embd.weight", e.tokens());
        int last = c.numberOfLayers() - 1;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            x = b.add(x, attention(e, p, h, cs, c.swaMask()[l], l < last));
            if (l == last) { // the lazy tail: the output row only
                x = e.lastRow(x);
            }
            h = Norm.rms(b, x, w.get(p + "post_attention_norm.weight"), eps);
            x = b.add(x, moe(b, w, p, h));
        }
        Value normed = Norm.rms(b, x, w.get("output_norm.weight"), eps);
        return w.linear("output.weight", normed);
    }

    private Value moe(HloBuilder b, WeightValues w, String p, Value h) {
        Value logits = linear(b, w, p + "ffn_gate_inp", h);
        Moe.Routing r = Moe.routeTopKSoftmax(b, logits, c.expertUsedCount());
        if (c.expertWeightsScale() != 1f) {
            r = new Moe.Routing(b.mulScalar(r.weights(), c.expertWeightsScale()), r.experts());
        }
        return Moe.experts(
                b,
                options.moe(),
                h,
                r,
                w.experts(p + "ffn_gate_exps.weight"),
                w.experts(p + "ffn_up_exps.weight"),
                w.experts(p + "ffn_down_exps.weight"),
                Moe.swigluOss(SWIGLU_LIMIT),
                new Moe.Biases(
                        w.get(p + "ffn_gate_exps.bias"),
                        w.get(p + "ffn_up_exps.bias"),
                        w.get(p + "ffn_down_exps.bias")));
    }

    /** {@code x · Wᵀ + bias} ({@code MatMul.gemm} then {@code Ops.addRowBiasInPlace}). */
    private static Value linear(HloBuilder b, WeightValues w, String name, Value x) {
        return Linear.apply(b, x, w.get(name + ".weight"), w.get(name + ".bias"));
    }

    private Value attention(
            LlmProgram.Entry e,
            String p,
            Value h,
            Value[] cs,
            boolean sliding,
            boolean batchKvF32) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), heads = c.numberOfHeads(), kvHeads = c.numberOfKeyValueHeads();
        int hd = c.headSize();
        Value q = b.reshape(linear(b, w, p + "attn_q", h), rows, heads, hd);
        Value k = b.reshape(linear(b, w, p + "attn_k", h), rows, kvHeads, hd);
        Value v = linear(b, w, p + "attn_v", h);
        q = Rope.neox(b, q, cs[0], cs[1]);
        k = Rope.neox(b, k, cs[0], cs[1]);
        Attention.Spec spec = Attention.Spec.causal(heads, kvHeads, hd);
        if (batchKvF32) {
            spec = spec.withBatchKvF32();
        }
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
                        e.count(),
                        w.get(p + "attn_sinks.weight"));
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        return linear(b, w, p + "attn_output", r.output());
    }
}
