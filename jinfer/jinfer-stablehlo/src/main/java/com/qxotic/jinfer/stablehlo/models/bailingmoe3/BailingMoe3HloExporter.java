package com.qxotic.jinfer.stablehlo.models.bailingmoe3;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.bailingmoe3.BailingMoe3;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.DeltaNet;
import com.qxotic.jinfer.stablehlo.nn.Ffn;
import com.qxotic.jinfer.stablehlo.nn.KimiDelta;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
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

/**
 * Exports BailingMoE3 ({@code BailingMoe3.forward} for one causal sequence) as StableHLO, with the
 * calling contract of {@link LlmProgram}. Every layer is {@code x += mixer(rmsnorm(x))}, then
 * {@code x += ffn(rmsnorm(x))}:
 *
 * <ul>
 *   <li>mixer, recurrent layers: Kimi Delta Attention ({@link KimiDelta}): Q, K, V projections each
 *       through a causal depthwise conv + SiLU, per-channel decay gate (safe {@code lb·sigmoid} or
 *       legacy {@code a·softplus}), L2-normalized Q/K, delta-rule scan, per-head RMS-norm with a
 *       sigmoid output gate;
 *   <li>mixer, attention layers: multi-head latent attention in the absorbed form of the Java
 *       model: one f16 latent cache row per position ({@code RMS-normed kv latent | NeoX-roped
 *       k_pe}), the query's no-RoPE part absorbed through {@code attn_k_b}, every head attending
 *       the one shared row (MQA, scale {@code 1/sqrt(qkNope + rope)}), {@code attn_v_b} per head, a
 *       sigmoid gate per head;
 *   <li>FFN: SwiGLU on the leading dense layers, else MoE: sigmoid router, grouped top-k on the
 *       biased probabilities ({@link Moe#selectGrouped}), optional renormalization, weights scale,
 *       SwiGLU experts and shared expert with optional per-layer clamps ({@link Moe#siluClamped}).
 * </ul>
 *
 * A NextN (MTP) layer is not exported: it only feeds speculative drafting, never the logits. (The
 * Java model runs it on every call, {@code synchronizeMtp}, for its drafting state; as of
 * 2026-12-03 that call fails, {@code MatMul.gemm} refusing the 3-D {@code mtpConcat} buffer, so
 * there is no reference for that state.)
 *
 * <p>State, in layer order: {@code blk.l.kv_cache} ({@code [Ctx, kvLora + rope]} f16) on attention
 * layers, {@code blk.l.ssm_state} ({@code [H, hd, hd]} f32) and {@code blk.l.conv_q_state /
 * conv_k_state / conv_v_state} ({@code [K−1, H·hd]} f32) on recurrent layers: the Java state's
 * buffers, so {@link #checkpoints} moves checkpoints either way with {@code
 * BailingMoe3CheckpointCodec}'s layout (models without NextN layer).
 */
public final class BailingMoe3HloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code moe}: how experts are evaluated; {@code rope}: the checkpoint's RoPE
     * schedule ({@code BailingMoe3.Weights.rope()}; {@code null}: plain with the configuration's
     * theta).
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            Moe.Impl moe,
            RoPE.Schedule rope) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Map.of(), Moe.Impl.AUTO, null);
        }

        public Options {
            formats = Map.copyOf(formats);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, moe, rope);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe, rope);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(contextCapacity, rowCounts, weightType, formats, impl, rope);
        }

        public Options withRope(RoPE.Schedule schedule) {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe, schedule);
        }

        public Quant.Format format(String name) {
            if (isF32(name)) {
                return Quant.Format.F32;
            }
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /** Norms, biases, conv taps and the KDA vectors: f32 in the checkpoint ({@code requireF32}). */
    static boolean isF32(String name) {
        return name.endsWith(".bias")
                || name.endsWith("norm.weight")
                || name.contains(".ssm_conv1d_")
                || name.endsWith(".ssm_a");
    }

    private final BailingMoe3.Configuration c;
    private final Options options;
    private final int heads, hd, inner, qk, cacheDim, layers;

    private BailingMoe3HloExporter(BailingMoe3.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.heads = c.numberOfHeads();
        this.hd = c.kdaHeadDim();
        this.inner = heads * hd;
        this.qk = c.qkNopeDim() + c.ropeDimensionCount();
        this.cacheDim = c.kvLoraRank() + c.ropeDimensionCount();
        this.layers = c.numberOfLayers();
    }

    /** The program and its manifest. */
    public static ExportedModel export(BailingMoe3.Configuration c, Options options) {
        BailingMoe3HloExporter e = new BailingMoe3HloExporter(c, options);
        return LlmProgram.export(
                "bailingmoe3",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    /**
     * Checkpoints in {@code BailingMoe3CheckpointCodec}'s layout: each attention layer's latent
     * rows, then each recurrent layer's recurrent state and Q, K, V conv states.
     *
     * @throws UnsupportedOperationException with a NextN layer (the codec also carries its cache
     *     and drafting hidden, which the program does not compute)
     */
    public static KvCheckpoints checkpoints(BailingMoe3.Configuration c) {
        if (c.nextnPredictLayers() != 0) {
            throw new UnsupportedOperationException(
                    "BailingMoe3 checkpoints with a NextN layer: its state is not exported");
        }
        int n = c.numberOfLayers();
        List<String> caches = new ArrayList<>();
        List<String> residues = new ArrayList<>();
        for (int l = 0; l < n; l++) {
            String p = "blk." + l + ".";
            if (attention(c, l)) {
                caches.add(p + "kv_cache");
            } else {
                residues.add(p + "ssm_state");
                residues.add(p + "conv_q_state");
                residues.add(p + "conv_k_state");
                residues.add(p + "conv_v_state");
            }
        }
        return KvCheckpoints.ofCaches(caches, residues);
    }

    private static boolean attention(BailingMoe3.Configuration c, int layer) {
        return c.isAttention()[layer];
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), lora = c.kvLoraRank(), vh = c.mlaValueHeadDim();
        int e = c.expertCount(), fe = c.expertFeedForwardLength();
        int sh = c.sharedFeedForwardLength(), ff = c.feedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < layers; l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "ffn_norm.weight", dim));
            if (attention(c, l)) {
                if (c.qLoraRank() == 0) {
                    s.add(slot(p + "attn_q.weight", (long) heads * qk, dim));
                } else {
                    s.add(slot(p + "attn_q_a.weight", c.qLoraRank(), dim));
                    s.add(slot(p + "attn_q_a_norm.weight", c.qLoraRank()));
                    s.add(slot(p + "attn_q_b.weight", (long) heads * qk, c.qLoraRank()));
                }
                s.add(slot(p + "attn_kv_a_mqa.weight", cacheDim, dim));
                s.add(slot(p + "attn_kv_a_norm.weight", lora));
                s.add(slot(p + "attn_k_b.weight", heads, lora, c.qkNopeDim()));
                s.add(slot(p + "attn_v_b.weight", heads, vh, lora));
                s.add(slot(p + "attn_gate.weight", heads, dim));
                s.add(slot(p + "attn_output.weight", dim, (long) heads * vh));
            } else {
                s.add(slot(p + "attn_q.weight", inner, dim));
                s.add(slot(p + "attn_k.weight", inner, dim));
                s.add(slot(p + "attn_v.weight", inner, dim));
                s.add(slot(p + "ssm_conv1d_q.weight", inner, c.convKernel()));
                s.add(slot(p + "ssm_conv1d_k.weight", inner, c.convKernel()));
                s.add(slot(p + "ssm_conv1d_v.weight", inner, c.convKernel()));
                s.add(slot(p + "ssm_f_a.weight", inner, dim));
                s.add(slot(p + "ssm_beta.weight", heads, dim));
                s.add(slot(p + "ssm_a", heads));
                s.add(slot(p + "ssm_dt.bias", inner));
                s.add(slot(p + "ssm_g_a.weight", inner, dim));
                s.add(slot(p + "ssm_norm.weight", hd));
                s.add(slot(p + "attn_output.weight", dim, inner));
            }
            if (l < c.denseLeadingLayers()) {
                s.add(slot(p + "ffn_gate.weight", ff, dim));
                s.add(slot(p + "ffn_up.weight", ff, dim));
                s.add(slot(p + "ffn_down.weight", dim, ff));
            } else {
                s.add(slot(p + "ffn_gate_inp.weight", e, dim));
                s.add(slot(p + "exp_probs_b.bias", e));
                s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
                s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
                s.add(slot(p + "ffn_gate_shexp.weight", sh, dim));
                s.add(slot(p + "ffn_up_shexp.weight", sh, dim));
                s.add(slot(p + "ffn_down_shexp.weight", dim, sh));
            }
        }
        return s;
    }

    /** {@code BailingMoe3.State}'s carried buffers, in layer order. */
    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        TensorType conv = TensorType.of(FloatType.F32, c.convKernel() - 1, inner);
        for (int l = 0; l < layers; l++) {
            String p = "blk." + l + ".";
            if (attention(c, l)) {
                s.add(
                        new Slot(
                                p + "kv_cache",
                                TensorType.of(FloatType.F16, options.contextCapacity(), cacheDim)));
            } else {
                s.add(new Slot(p + "ssm_state", TensorType.of(FloatType.F32, heads, hd, hd)));
                s.add(new Slot(p + "conv_q_state", conv));
                s.add(new Slot(p + "conv_k_state", conv));
                s.add(new Slot(p + "conv_v_state", conv));
            }
        }
        return s;
    }

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        RoPE.Schedule schedule =
                options.rope() != null
                        ? options.rope()
                        : RoPE.plain(c.ropeDimensionCount(), c.ropeTheta());
        Value[] cs =
                Rope.cosSin(b, e.positions(), Rope.Tables.of(schedule, c.ropeDimensionCount() / 2));
        Value x = w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < layers; l++) {
            x = decoderBlock(e, l, x, cs);
        }
        return w.linear(
                "output.weight", Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps));
    }

    private Value decoderBlock(LlmProgram.Entry e, int l, Value x, Value[] cs) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        String p = "blk." + l + ".";
        Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), c.rmsNormEps());
        x = b.add(x, attention(c, l) ? mla(e, p, h, cs) : kda(e, p, h));
        h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), c.rmsNormEps());
        Value ffn =
                l < c.denseLeadingLayers()
                        ? Ffn.swiglu(
                                b,
                                h,
                                w.get(p + "ffn_gate.weight"),
                                w.get(p + "ffn_up.weight"),
                                w.get(p + "ffn_down.weight"))
                        : moe(e, l, p, h);
        return b.add(x, ffn);
    }

    private Value kda(LlmProgram.Entry e, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Map<String, Value> state = e.state();
        float eps = c.rmsNormEps();
        Value[] conv = new Value[3];
        String[] parts = {"q", "k", "v"};
        for (int i = 0; i < 3; i++) {
            String s = p + "conv_" + parts[i] + "_state";
            Value[] r =
                    DeltaNet.causalConvSilu(
                            b,
                            w.linear(p + "attn_" + parts[i] + ".weight", h),
                            w.get(p + "ssm_conv1d_" + parts[i] + ".weight"),
                            state.get(s),
                            e.count());
            conv[i] = r[0];
            state.put(s, r[1]);
        }
        Value[] g =
                KimiDelta.gates(
                        b,
                        w.linear(p + "ssm_f_a.weight", h),
                        w.linear(p + "ssm_beta.weight", h),
                        w.get(p + "ssm_dt.bias"),
                        w.get(p + "ssm_a"),
                        heads,
                        hd,
                        c.safeKdaGate(),
                        c.kdaGateLowerBound());
        Value[] r =
                KimiDelta.scan(
                        b,
                        KimiDelta.l2(b, conv[0], heads, hd, eps),
                        KimiDelta.l2(b, conv[1], heads, hd, eps),
                        conv[2],
                        g[0],
                        g[1],
                        state.get(p + "ssm_state"),
                        e.count());
        state.put(p + "ssm_state", r[1]);
        Value y =
                KimiDelta.postNorm(
                        b,
                        r[0],
                        w.linear(p + "ssm_g_a.weight", h),
                        w.get(p + "ssm_norm.weight"),
                        eps);
        return w.linear(p + "attn_output.weight", y);
    }

    private Value mla(LlmProgram.Entry e, String p, Value h, Value[] cs) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        int t = e.rows(), lora = c.kvLoraRank(), nope = c.qkNopeDim();
        int rope = c.ropeDimensionCount(), vh = c.mlaValueHeadDim();
        Value qAll =
                c.qLoraRank() == 0
                        ? w.linear(p + "attn_q.weight", h)
                        : w.linear(
                                p + "attn_q_b.weight",
                                Norm.rms(
                                        b,
                                        w.linear(p + "attn_q_a.weight", h),
                                        w.get(p + "attn_q_a_norm.weight"),
                                        eps));
        Value kvAll = w.linear(p + "attn_kv_a_mqa.weight", h);
        Value latent =
                Norm.rms(
                        b, b.sliceAxis(kvAll, 1, 0, lora), w.get(p + "attn_kv_a_norm.weight"), eps);
        Value kPe =
                Rope.neox(
                        b,
                        b.reshape(b.sliceAxis(kvAll, 1, lora, cacheDim), t, 1, rope),
                        cs[0],
                        cs[1]);
        Value kvRow = b.concatenate(1, latent, b.reshape(kPe, t, rope));

        Value q3 = b.reshape(qAll, t, heads, qk);
        Value qPe = Rope.neox(b, b.sliceAxis(q3, 2, nope, qk), cs[0], cs[1]);
        // absorbed: q_latent[t,h,:] = attn_k_b[h] · q_nope[t,h,:]   → [H, T, lora]
        Value qLatent =
                b.dotGeneral(
                        b.sliceAxis(q3, 2, 0, nope),
                        w.get(p + "attn_k_b.weight"),
                        new long[] {1},
                        new long[] {0},
                        new long[] {2},
                        new long[] {2});
        Value qPacked =
                b.reshape(
                        b.concatenate(2, b.transpose(qLatent, 1, 0, 2), qPe),
                        t,
                        (long) heads * cacheDim);
        Value cache = e.state().get(p + "kv_cache");
        Attention.Result r =
                Attention.gqa(
                        b,
                        new Attention.Spec(
                                heads, 1, cacheDim, (float) (1.0 / Math.sqrt(qk)), 0, true, false),
                        qPacked,
                        kvRow,
                        kvRow,
                        cache,
                        cache,
                        e.pos(),
                        e.count());
        e.state().put(p + "kv_cache", r.keyCache());
        Value outLatent = b.sliceAxis(b.reshape(r.output(), t, heads, cacheDim), 2, 0, lora);
        // v[t,h,:] = attn_v_b[h] · out_latent[t,h,:]   → [H, T, vh]
        Value v =
                b.dotGeneral(
                        outLatent,
                        w.get(p + "attn_v_b.weight"),
                        new long[] {1},
                        new long[] {0},
                        new long[] {2},
                        new long[] {2});
        Value projected = b.reshape(b.transpose(v, 1, 0, 2), t, (long) heads * vh);
        Value gated = KimiDelta.headSigmoid(b, projected, w.linear(p + "attn_gate.weight", h));
        return w.linear(p + "attn_output.weight", gated);
    }

    private Value moe(LlmProgram.Entry e, int l, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Value probs = b.logistic(w.linear(p + "ffn_gate_inp.weight", h));
        Moe.Routing r =
                Moe.selectGrouped(
                        b,
                        probs,
                        w.get(p + "exp_probs_b.bias"),
                        c.expertUsedCount(),
                        c.expertGroupCount(),
                        c.expertGroupCountUsed());
        Value weights = r.weights();
        if (c.normalizeExpertWeights()) {
            Value sum = b.reduceSum(weights, 1);
            weights =
                    b.div(weights, b.broadcastInDim(sum, new long[] {0}, HloBuilder.dims(weights)));
        }
        if (c.expertWeightsScale() != 1f) {
            weights = b.mulScalar(weights, c.expertWeightsScale());
        }
        Value out =
                Moe.experts(
                        b,
                        options.moe(),
                        h,
                        new Moe.Routing(weights, r.experts()),
                        w.experts(p + "ffn_gate_exps.weight"),
                        w.experts(p + "ffn_up_exps.weight"),
                        w.experts(p + "ffn_down_exps.weight"),
                        swiglu(c.expertSwiGluClamp()[l]));
        Value shared =
                swiglu(c.sharedSwiGluClamp()[l])
                        .apply(
                                b,
                                w.linear(p + "ffn_gate_shexp.weight", h),
                                w.linear(p + "ffn_up_shexp.weight", h));
        return b.add(out, w.linear(p + "ffn_down_shexp.weight", shared));
    }

    /** {@code BailingMoe3.swiglu}: a clamp only above {@code 1e-6}. */
    private static Moe.Gated swiglu(float clamp) {
        return clamp > 1e-6f ? Moe.siluClamped(clamp) : Moe.SWIGLU;
    }
}
