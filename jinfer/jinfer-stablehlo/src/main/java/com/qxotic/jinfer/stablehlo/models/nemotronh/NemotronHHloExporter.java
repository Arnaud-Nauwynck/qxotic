package com.qxotic.jinfer.stablehlo.models.nemotronh;

import com.qxotic.jinfer.models.nemotronh.NemotronH;
import com.qxotic.jinfer.models.nemotronh.NemotronH.LayerType;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.Mamba2;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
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
 * Exports Nemotron-H ({@code NemotronH.forward} for one causal sequence) as StableHLO, with the
 * calling contract of {@link LlmProgram}. Every layer is {@code x += mixer(rmsnorm(x))} with one
 * mixer per layer:
 *
 * <ul>
 *   <li>SSM: Mamba2 ({@link Mamba2#mixer}: {@code ssm_in}, softplus time steps, causal depthwise
 *       conv + bias + SiLU, selective scan, {@code silu(z)} gate), grouped RMS-norm, {@code
 *       ssm_out};
 *   <li>attention: GQA without positional encoding, f16 linear cache (written before attending, as
 *       the Java model: the batch's own K/V are rounded through f16);
 *   <li>MoE: sigmoid router with an optional selection-only bias, top-k, optional renormalization
 *       ({@code Σ} clamped at {@code 6.1e-5}), weights scale, ReLU² experts ({@code up}, {@code
 *       down}, no gate), optional ReLU² shared expert.
 * </ul>
 *
 * Final RMS-norm and the head.
 *
 * <p>State, in layer order: {@code blk.l.key_cache} / {@code value_cache} ({@code [Ctx, kvDim]}
 * f16) on attention layers, {@code blk.l.conv_state} ({@code [K−1, channels]} f32) and {@code
 * blk.l.ssm_state} ({@code [inner, N]} f32) on SSM layers: the Java state's buffers, so {@link
 * #checkpoints} moves checkpoints either way with {@code NemotronHCheckpointCodec}'s layout.
 */
public final class NemotronHHloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}: as for every
     * exporter; {@code moe}: how experts are evaluated; {@code tensors}: the checkpoint's tensor
     * names, which decide the optional weights ({@code ssm_conv1d.bias}, {@code exp_probs_b}, the
     * shared expert); {@code null}: none of them.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            Moe.Impl moe,
            Set<String> tensors) {
        public Options(int contextCapacity, int... rowCounts) {
            this(contextCapacity, rowCounts, FloatType.F32, Map.of(), Moe.Impl.AUTO, null);
        }

        public Options {
            formats = Map.copyOf(formats);
            tensors = tensors == null ? null : Set.copyOf(tensors);
        }

        public Options withWeightType(ElementType type) {
            return new Options(contextCapacity, rowCounts, type, formats, moe, tensors);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe, tensors);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(contextCapacity, rowCounts, weightType, formats, impl, tensors);
        }

        public Options withTensors(Set<String> names) {
            return new Options(contextCapacity, rowCounts, weightType, formats, moe, names);
        }

        public Quant.Format format(String name) {
            if (isF32(name)) {
                return Quant.Format.F32;
            }
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /** Norms, biases, conv taps and the SSM vectors: f32 in the checkpoint ({@code requireF32}). */
    static boolean isF32(String name) {
        return name.endsWith(".bias")
                || name.endsWith("norm.weight")
                || name.endsWith("ssm_conv1d.weight")
                || name.endsWith(".ssm_a")
                || name.endsWith(".ssm_d");
    }

    private final NemotronH.Configuration c;
    private final Options options;
    private final Mamba2.Spec ssm;

    private NemotronHHloExporter(NemotronH.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.ssm =
                new Mamba2.Spec(
                        c.ssmInnerSize(),
                        c.ssmTimeStepRank(),
                        c.ssmGroupCount(),
                        c.ssmStateSize(),
                        c.ssmConvKernel());
    }

    /** The program and its manifest. */
    public static ExportedModel export(NemotronH.Configuration c, Options options) {
        NemotronHHloExporter e = new NemotronHHloExporter(c, options);
        // every exported checkpoint is the MoE form (NemotronH refuses a dense nemotron_h), also
        // one whose general.architecture says nemotron_h
        return LlmProgram.export(
                "nemotron_h_moe",
                options.contextCapacity(),
                options.rowCounts(),
                e.weightSlots(),
                e.stateSlots(),
                options::format,
                e::body);
    }

    /**
     * Checkpoints in {@code NemotronHCheckpointCodec}'s layout: each attention layer's K then V
     * rows, then each SSM layer's recurrent state and conv state.
     */
    public static KvCheckpoints checkpoints(NemotronH.Configuration c) {
        List<String> attention = new ArrayList<>();
        List<String> residues = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            switch (c.layerTypes()[l]) {
                case ATTENTION -> attention.add("blk." + l + ".");
                case SSM -> {
                    residues.add("blk." + l + ".ssm_state");
                    residues.add("blk." + l + ".conv_state");
                }
                case MOE -> {}
            }
        }
        return new KvCheckpoints(attention, residues);
    }

    private boolean has(String name) {
        return options.tensors() != null && options.tensors().contains(name);
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private int kvDim() {
        return c.numberOfKeyValueHeads() * c.headSize();
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), q = c.numberOfHeads() * c.headSize(), kv = kvDim();
        int inner = ssm.inner(), h = ssm.heads(), ch = ssm.channels();
        int e = c.expertCount(), fe = c.expertFeedForwardLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            s.add(slot(p + "attn_norm.weight", dim));
            switch (c.layerTypes()[l]) {
                case SSM -> {
                    s.add(slot(p + "ssm_in.weight", ssm.projection(), dim));
                    s.add(slot(p + "ssm_conv1d.weight", ch, c.ssmConvKernel()));
                    if (has(p + "ssm_conv1d.bias")) {
                        s.add(slot(p + "ssm_conv1d.bias", ch));
                    }
                    s.add(slot(p + "ssm_a", h));
                    s.add(slot(p + "ssm_d", h));
                    s.add(slot(p + "ssm_dt.bias", h));
                    s.add(slot(p + "ssm_norm.weight", inner));
                    s.add(slot(p + "ssm_out.weight", dim, inner));
                }
                case ATTENTION -> {
                    s.add(slot(p + "attn_q.weight", q, dim));
                    s.add(slot(p + "attn_k.weight", kv, dim));
                    s.add(slot(p + "attn_v.weight", kv, dim));
                    s.add(slot(p + "attn_output.weight", dim, q));
                }
                case MOE -> {
                    s.add(slot(p + "ffn_gate_inp.weight", e, dim));
                    if (has(p + "exp_probs_b.bias")) {
                        s.add(slot(p + "exp_probs_b.bias", e));
                    }
                    s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
                    s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
                    if (has(p + "ffn_up_shexp.weight")) {
                        int sh = c.expertSharedFeedForwardLength();
                        s.add(slot(p + "ffn_up_shexp.weight", sh, dim));
                        s.add(slot(p + "ffn_down_shexp.weight", dim, sh));
                    }
                }
            }
        }
        return s;
    }

    /** {@code NemotronH.State}'s carried buffers, in layer order. */
    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            switch (c.layerTypes()[l]) {
                case ATTENTION -> {
                    TensorType cache =
                            TensorType.of(FloatType.F16, options.contextCapacity(), kvDim());
                    s.add(new Slot(p + "key_cache", cache));
                    s.add(new Slot(p + "value_cache", cache));
                }
                case SSM -> {
                    s.add(
                            new Slot(
                                    p + "conv_state",
                                    TensorType.of(
                                            FloatType.F32, c.ssmConvKernel() - 1, ssm.channels())));
                    s.add(
                            new Slot(
                                    p + "ssm_state",
                                    TensorType.of(FloatType.F32, ssm.inner(), c.ssmStateSize())));
                }
                case MOE -> {}
            }
        }
        return s;
    }

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        Value x = w.rows("token_embd.weight", e.tokens());
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            LayerType type = c.layerTypes()[l];
            Value branch =
                    switch (type) {
                        case SSM -> ssm(e, p, h);
                        case ATTENTION -> attention(e, p, h);
                        case MOE -> moe(e, p, h);
                    };
            x = b.add(x, branch);
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return w.linear("output.weight", last);
    }

    private Value ssm(LlmProgram.Entry e, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Map<String, Value> state = e.state();
        String bias = p + "ssm_conv1d.bias";
        Value[] r =
                Mamba2.mixer(
                        b,
                        ssm,
                        w.linear(p + "ssm_in.weight", h),
                        w.get(p + "ssm_conv1d.weight"),
                        has(bias) ? w.get(bias) : null,
                        w.get(p + "ssm_a"),
                        w.get(p + "ssm_d"),
                        w.get(p + "ssm_dt.bias"),
                        state.get(p + "conv_state"),
                        state.get(p + "ssm_state"),
                        e.count());
        state.put(p + "conv_state", r[1]);
        state.put(p + "ssm_state", r[2]);
        Value y =
                Mamba2.groupedRmsNorm(
                        b, r[0], w.get(p + "ssm_norm.weight"), c.ssmGroupCount(), c.rmsNormEps());
        return w.linear(p + "ssm_out.weight", y);
    }

    private Value attention(LlmProgram.Entry e, String p, Value h) {
        WeightValues w = e.weights();
        Map<String, Value> state = e.state();
        Attention.Result r =
                Attention.gqa(
                        e.b(),
                        Attention.Spec.causal(
                                c.numberOfHeads(), c.numberOfKeyValueHeads(), c.headSize()),
                        w.linear(p + "attn_q.weight", h),
                        w.linear(p + "attn_k.weight", h),
                        w.linear(p + "attn_v.weight", h),
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        e.pos(),
                        e.count());
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        return w.linear(p + "attn_output.weight", r.output());
    }

    private Value moe(LlmProgram.Entry e, String p, Value h) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int k = Math.min(c.expertUsedCount(), c.expertCount());
        Value probs = b.logistic(w.linear(p + "ffn_gate_inp.weight", h));
        String bias = p + "exp_probs_b.bias";
        Moe.Routing r = Moe.selectProbs(b, probs, has(bias) ? w.get(bias) : null, k);
        Value weights = r.weights();
        long[] d = HloBuilder.dims(weights);
        if (c.expertWeightsNorm()) {
            // llama.cpp norm_w: w /= clamp(Σw, 6.1e-5, ∞)
            Value sum = b.reduceSum(weights, 1);
            sum = b.max(sum, b.splatLike(sum, 6.103515625e-5));
            weights = b.div(weights, b.broadcastInDim(sum, new long[] {0}, d));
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
                        null,
                        w.experts(p + "ffn_up_exps.weight"),
                        w.experts(p + "ffn_down_exps.weight"),
                        Moe.RELU_SQR);
        if (has(p + "ffn_up_shexp.weight")) {
            Value s = Moe.RELU_SQR.apply(b, null, w.linear(p + "ffn_up_shexp.weight", h));
            out = b.add(out, w.linear(p + "ffn_down_shexp.weight", s));
        }
        return out;
    }
}
