package com.qxotic.jinfer.stablehlo.models.gemma4;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.gemma4.Gemma4;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Activations;
import com.qxotic.jinfer.stablehlo.nn.Attention;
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
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Exports Gemma 4's text backbone ({@code Gemma4.forward} on token rows) as StableHLO, with the
 * calling contract of {@link LlmProgram}:
 *
 * <ul>
 *   <li>embedding × {@code √D}; with per-layer inputs (PLE, E2B / E4B): {@code (rmsnorm(x ·
 *       per_layer_model_projᵀ / √D) + per_layer_token_embd[token] · √P) / √2}, one {@code [P]}
 *       slice per layer;
 *   <li>per layer: GQA attention with scale 1 (per-head RMS-norm on Q and K, NeoX RoPE with the
 *       sliding or the full layers' schedule and head size, V RMS-normed without weight and taken
 *       from the raw K when the layer has no {@code attn_v}; window {@code W} on sliding layers),
 *       post-norm, residual; a GeGLU FFN, post-norm, residual; on MoE layers the dense FFN is the
 *       shared expert ({@code post_ffw_norm_1}) and the routed experts ({@code pre_ffw_norm_2}
 *       input, router on {@code rmsnorm(x) · ffn_gate_inp.scale / √D}, softmax → top-k →
 *       renormalized, × {@code ffn_down_exps.scale[e]}, GeGLU on the packed {@code gate|up}, {@code
 *       post_ffw_norm_2}) are added to it before {@code post_ffw_norm}; then the PLE merge ({@code
 *       x += rmsnorm(proj(gelu(inp_gate · x) · ple_l))}) and {@code layer_output_scale};
 *   <li>final RMS-norm, the head, the logit soft-cap.
 * </ul>
 *
 * <p>KV sharing: layers {@code ≥ ownKvLayers} compute no K/V and attend the cache of the last own
 * layer of their kind ({@code ownKv − 2} sliding, {@code ownKv − 1} full) together with that
 * layer's batch rows, exactly as the Java model does; they have no state. The Java model's lazy
 * tail in a prefill (only the output row through the shared layers, the batch's earlier rows read
 * back from the f16 cache) is reproduced on the output row; the other rows still run (their results
 * are not used).
 *
 * <p>State, for each own-KV layer: {@code blk.l.key_cache} / {@code value_cache} f16, a ring of
 * {@code W} rows on sliding layers (slot {@code pos mod W}, as the Java state keeps them; {@code
 * Options.withLinearCaches()} for linear ones), {@code [Ctx, kvDim]} on the others. {@link
 * #checkpoints} moves checkpoints either way with {@code Gemma4CheckpointCodec}'s layout.
 *
 * <p>Media rows ({@link Options#withMedia}): {@code embed_N} entries read the towers' rows as
 * {@code Gemma4.forwardEmbeddings} (no {@code √D}, per-layer inputs of the pad token); an image
 * block ({@code bidirectional}) attends as one group, every row seeing the whole block and the
 * cache causally (through the window on sliding layers), as {@code
 * FlashAttention.slidingWindowPrefill} with {@code bidir}. The towers stay on the Java side.
 *
 * <p>Not exported: the MTP draft sidecar.
 */
public final class Gemma4HloExporter {

    /**
     * {@code contextCapacity}, {@code rowCounts}, {@code weightType}, {@code formats}, {@code moe}:
     * as for every exporter; {@code ropeFull}: the full layers' schedule as {@code
     * Gemma4.loadWeights} builds it ({@code Weights.ropeFull()}, frequency factors from {@code
     * rope_freqs.weight}), {@code null} for a plain one; {@code tensors}: the checkpoint's tensor
     * names, which decide the optional weights ({@code attn_v}, {@code layer_output_scale}, PLE,
     * MoE per layer), {@code null} for the defaults (every own-KV layer has {@code attn_v}, no
     * output scale, PLE when {@code embeddingLengthPerLayer > 0}, MoE on every layer of a MoE
     * configuration).
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Map<String, Quant.Format> formats,
            Moe.Impl moe,
            RoPE.Schedule ropeFull,
            Set<String> tensors,
            boolean ringCaches,
            boolean rationalTanh,
            int[] embedRows,
            int padToken) {
        public Options(int contextCapacity, int... rowCounts) {
            this(
                    contextCapacity,
                    rowCounts,
                    FloatType.F32,
                    Map.of(),
                    Moe.Impl.AUTO,
                    null,
                    null,
                    true,
                    false,
                    new int[0],
                    0);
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
                    moe,
                    ropeFull,
                    tensors,
                    ringCaches,
                    rationalTanh,
                    embedRows,
                    padToken);
        }

        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    moe,
                    ropeFull,
                    tensors,
                    ringCaches,
                    rationalTanh,
                    embedRows,
                    padToken);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    impl,
                    ropeFull,
                    tensors,
                    ringCaches,
                    rationalTanh,
                    embedRows,
                    padToken);
        }

        public Options withRope(RoPE.Schedule full) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    moe,
                    full,
                    tensors,
                    ringCaches,
                    rationalTanh,
                    embedRows,
                    padToken);
        }

        public Options withTensors(Set<String> names) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    moe,
                    ropeFull,
                    names,
                    ringCaches,
                    rationalTanh,
                    embedRows,
                    padToken);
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
                    moe,
                    ropeFull,
                    tensors,
                    false,
                    rationalTanh,
                    embedRows,
                    padToken);
        }

        /**
         * GELU and the soft-cap through jinfer's rational tanh ({@code Ops.tanhVec}) instead of
         * {@code tanh}: the Java model's function to the last bit of the approximation, for parity
         * tests (the default, exact {@code tanh}, differs by ~1e-6 per activation).
         */
        public Options withRationalTanh() {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    moe,
                    ropeFull,
                    tensors,
                    ringCaches,
                    true,
                    embedRows,
                    padToken);
        }

        /**
         * Padded {@code embed_N} entries, one per {@code N}: media rows ({@code
         * Batch.Input.Embeddings}, {@code [N, embeddingLength]} f32) read as {@code
         * Gemma4.forwardEmbeddings} does (rows unscaled, per-layer inputs of {@code padToken}, the
         * tokenizer's {@code <pad>}), with the {@code block} flag: a bidirectional block (images)
         * attends as one group.
         */
        public Options withMedia(int padToken, int... embedRows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    formats,
                    moe,
                    ropeFull,
                    tensors,
                    ringCaches,
                    rationalTanh,
                    embedRows,
                    padToken);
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

    /** Norms and scales: f32 in the checkpoint ({@code requireF32 / findF32}). */
    static boolean isF32(String name) {
        return name.endsWith("norm.weight")
                || name.endsWith(".scale")
                || name.endsWith("layer_output_scale.weight");
    }

    private final Gemma4.Configuration c;
    private final Options options;
    private final int layers, ownKv;

    private Gemma4HloExporter(Gemma4.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.layers = c.numberOfLayers();
        this.ownKv = c.ownKvLayers();
        for (int l = ownKv; l < layers; l++) {
            int s = kvSource(l);
            if (s < 0 || s >= ownKv || c.isSwa()[s] != c.isSwa()[l] || kvHeads(s) != kvHeads(l)) {
                throw new IllegalArgumentException("layer " + l + " cannot share KV with " + s);
            }
        }
    }

    /** The program and its manifest. */
    public static ExportedModel export(Gemma4.Configuration c, Options options) {
        Gemma4HloExporter e = new Gemma4HloExporter(c, options);
        return LlmProgram.export(
                "gemma4",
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
     * Checkpoints in {@code Gemma4CheckpointCodec}'s layout: each own-KV layer's K then V rows
     * (through the ring on sliding layers); the shared layers carry nothing.
     */
    public static KvCheckpoints checkpoints(Gemma4.Configuration c) {
        return KvCheckpoints.ofLayers(c.ownKvLayers());
    }

    // ---- geometry, as Gemma4.Configuration's (package-private) helpers

    private int kvSource(int l) {
        return l < ownKv ? l : ownKv - (c.isSwa()[l] ? 2 : 1);
    }

    private int headSize(int l) {
        return c.isSwa()[l] ? c.headSizeSwa() : c.headSizeFull();
    }

    private int kvHeads(int l) {
        return c.numberOfKeyValueHeadsPerLayer()[l];
    }

    private int queryDim(int l) {
        return c.numberOfHeads() * headSize(l);
    }

    private int kvDim(int l) {
        return kvHeads(l) * headSize(l);
    }

    // ---- optional weights

    private boolean has(String name, boolean absentDefault) {
        return options.tensors() == null ? absentDefault : options.tensors().contains(name);
    }

    private boolean rational() {
        return options.rationalTanh();
    }

    private boolean ple() {
        return c.embeddingLengthPerLayer() > 0 && has("per_layer_token_embd.weight", true);
    }

    private boolean moe(int l) {
        return c.expertCount() > 0 && has("blk." + l + ".ffn_gate_inp.weight", true);
    }

    private boolean hasV(int l) {
        return l < ownKv && has("blk." + l + ".attn_v.weight", true);
    }

    private boolean outputScale(int l) {
        return has("blk." + l + ".layer_output_scale.weight", false);
    }

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength(), vocab = c.vocabularySize();
        int pl = c.embeddingLengthPerLayer();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", vocab, dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", vocab, dim));
        if (ple()) {
            s.add(slot("per_layer_token_embd.weight", vocab, (long) pl * layers));
            s.add(slot("per_layer_model_proj.weight", (long) pl * layers, dim));
            s.add(slot("per_layer_proj_norm.weight", pl));
        }
        for (int l = 0; l < layers; l++) {
            String p = "blk." + l + ".";
            int hd = headSize(l), q = queryDim(l), kv = kvDim(l), f = c.feedForwardLength()[l];
            s.add(slot(p + "attn_norm.weight", dim));
            s.add(slot(p + "attn_q.weight", q, dim));
            s.add(slot(p + "attn_q_norm.weight", hd));
            if (l < ownKv) {
                s.add(slot(p + "attn_k.weight", kv, dim));
                if (hasV(l)) {
                    s.add(slot(p + "attn_v.weight", kv, dim));
                }
                s.add(slot(p + "attn_k_norm.weight", hd));
            }
            s.add(slot(p + "attn_output.weight", dim, q));
            s.add(slot(p + "post_attention_norm.weight", dim));
            s.add(slot(p + "ffn_norm.weight", dim));
            s.add(slot(p + "ffn_gate.weight", f, dim));
            s.add(slot(p + "ffn_up.weight", f, dim));
            s.add(slot(p + "ffn_down.weight", dim, f));
            s.add(slot(p + "post_ffw_norm.weight", dim));
            if (moe(l)) {
                int e = c.expertCount(), fe = c.expertFeedForwardLength();
                s.add(slot(p + "ffn_gate_inp.weight", e, dim));
                s.add(slot(p + "ffn_gate_inp.scale", dim));
                s.add(slot(p + "ffn_gate_up_exps.weight", e, 2L * fe, dim));
                s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
                s.add(slot(p + "ffn_down_exps.scale", e));
                s.add(slot(p + "post_ffw_norm_1.weight", dim));
                s.add(slot(p + "pre_ffw_norm_2.weight", dim));
                s.add(slot(p + "post_ffw_norm_2.weight", dim));
            }
            if (ple()) {
                s.add(slot(p + "inp_gate.weight", pl, dim));
                s.add(slot(p + "proj.weight", dim, pl));
                s.add(slot(p + "post_norm.weight", dim));
            }
            if (outputScale(l)) {
                s.add(slot(p + "layer_output_scale.weight", 1));
            }
        }
        return s;
    }

    /**
     * Sliding layers keep a ring of {@code slidingWindow} rows, as the Java model does ({@code
     * kvCachePositions = min(capacity, W)}, slot {@code pos & (W−1)}), unless linear caches were
     * asked for.
     */
    private boolean ring(int l) {
        return c.isSwa()[l]
                && options.ringCaches()
                && c.slidingWindow() < options.contextCapacity();
    }

    /** {@code Gemma4.State}'s caches: own-KV layers only. */
    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < ownKv; l++) {
            long rows = ring(l) ? c.slidingWindow() : options.contextCapacity();
            TensorType cache = TensorType.of(FloatType.F16, rows, kvDim(l));
            s.add(new Slot("blk." + l + ".key_cache", cache));
            s.add(new Slot("blk." + l + ".value_cache", cache));
        }
        return s;
    }

    /** An own-KV layer's batch K / V rows (f32, normed, K rotated) and its caches on entry. */
    private record Kv(Value k, Value v, Value keyCache, Value valueCache) {}

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        int dim = c.embeddingLength();
        RoPE.Schedule full =
                options.ropeFull() != null
                        ? options.ropeFull()
                        : RoPE.plain(c.headSizeFull(), c.ropeThetaFull());
        RoPE.Schedule swa = RoPE.plain(c.headSizeSwa(), c.ropeThetaSwa());
        Value positions = e.positions();
        Value[] csFull = Rope.cosSin(b, positions, Rope.Tables.of(full, c.headSizeFull() / 2));
        Value[] csSwa = Rope.cosSin(b, positions, Rope.Tables.of(swa, c.headSizeSwa() / 2));

        Value x, pleTokens;
        if (e.embedding()) {
            // Gemma4.forwardEmbeddings: the rows as they are, per-layer inputs of the pad token
            x = e.embeddings();
            pleTokens =
                    b.broadcastInDim(
                            b.scalar(IntegerType.I32, options.padToken()), new long[0], e.rows());
        } else {
            x = b.mulScalar(w.rows("token_embd.weight", e.tokens()), (float) Math.sqrt(dim));
            pleTokens = e.tokens();
        }
        Value ple = ple() ? perLayerInputs(e, x, pleTokens) : null; // [T, L, P]

        Kv[] kvs = new Kv[ownKv];
        for (int l = 0; l < layers; l++) {
            String p = "blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "attn_norm.weight"), eps);
            Value a = attention(e, l, p, h, c.isSwa()[l] ? csSwa : csFull, kvs);
            x = b.add(x, Norm.rms(b, a, w.get(p + "post_attention_norm.weight"), eps));
            Value f = moe(l) ? moeFfn(e, p, x) : denseFfn(e, p, x);
            x = b.add(x, Norm.rms(b, f, w.get(p + "post_ffw_norm.weight"), eps));
            if (ple != null) {
                x = b.add(x, mergePerLayerInput(e, p, x, perLayer(b, ple, l)));
            }
            if (outputScale(l)) {
                Value s = b.reshape(w.get(p + "layer_output_scale.weight"));
                x = b.mul(x, b.broadcastInDim(s, new long[0], HloBuilder.dims(x)));
            }
        }
        Value last = Norm.rms(b, e.lastRow(x), w.get("output_norm.weight"), eps);
        return Activations.softcap(
                b, w.linear("output.weight", last), c.logitSoftcapping(), rational());
    }

    /**
     * {@code Gemma4.buildPerLayerInputs}: {@code (rmsnorm_l(x · projᵀ / √D) + table[token] · √P) /
     * √2}, {@code [T, L, P]}.
     */
    private Value perLayerInputs(LlmProgram.Entry e, Value x, Value tokens) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        int rows = e.rows(), pl = c.embeddingLengthPerLayer(), dim = c.embeddingLength();
        Value proj = w.linear("per_layer_model_proj.weight", x);
        proj = b.mulScalar(proj, (float) (1.0 / Math.sqrt(dim)));
        proj =
                Norm.rms(
                        b,
                        b.reshape(proj, rows, layers, pl),
                        w.get("per_layer_proj_norm.weight"),
                        c.rmsNormEps());
        Value token = w.rows("per_layer_token_embd.weight", tokens);
        token = b.mulScalar(b.reshape(token, rows, layers, pl), (float) Math.sqrt(pl));
        return b.mulScalar(b.add(proj, token), (float) (1.0 / Math.sqrt(2.0)));
    }

    /** Layer {@code l}'s slice {@code [T, P]} of the per-layer inputs {@code [T, L, P]}. */
    private Value perLayer(HloBuilder b, Value ple, int l) {
        long[] d = HloBuilder.dims(ple);
        return b.reshape(b.sliceAxis(ple, 1, l, l + 1), d[0], d[2]);
    }

    /** {@code Gemma4.mergePerLayerInput}: {@code rmsnorm(proj(gelu(inp_gate · x) · ple_l))}. */
    private Value mergePerLayerInput(LlmProgram.Entry e, String p, Value x, Value pleL) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Value g = Activations.geluMultiply(b, w.linear(p + "inp_gate.weight", x), pleL, rational());
        return Norm.rms(
                b, w.linear(p + "proj.weight", g), w.get(p + "post_norm.weight"), c.rmsNormEps());
    }

    /** {@code Gemma4.denseMlp}: GeGLU on {@code rmsnorm(x) · ffn_norm}. */
    private Value denseFfn(LlmProgram.Entry e, String p, Value x) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        Value h = Norm.rms(b, x, w.get(p + "ffn_norm.weight"), c.rmsNormEps());
        Value g = w.linear(p + "ffn_gate.weight", h);
        Value u = w.linear(p + "ffn_up.weight", h);
        return w.linear(p + "ffn_down.weight", Activations.geluMultiply(b, g, u, rational()));
    }

    /**
     * {@code Gemma4.moeFeedForward} before its final post-norm: {@code rmsnorm₁(dense(x)) +
     * rmsnorm₂(experts(x))}.
     */
    private Value moeFfn(LlmProgram.Entry e, String p, Value x) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        int dim = c.embeddingLength(), fe = c.expertFeedForwardLength();
        Value shared = Norm.rms(b, denseFfn(e, p, x), w.get(p + "post_ffw_norm_1.weight"), eps);

        Value normed = Norm.rmsNoWeight(b, x, eps);
        long[] xd = HloBuilder.dims(x);
        Value input = b.mul(normed, b.broadcastTo(w.get(p + "pre_ffw_norm_2.weight"), xd));
        Value routerInput =
                b.mulScalar(
                        b.mul(normed, b.broadcastTo(w.get(p + "ffn_gate_inp.scale"), xd)),
                        (float) (1.0 / Math.sqrt(dim)));
        Moe.Routing r =
                Moe.route(b, routerInput, w.get(p + "ffn_gate_inp.weight"), c.expertUsedCount());
        // the per-expert down scale, folded into the combine weights (as Moe.dispatch does)
        long[] rd = HloBuilder.dims(r.experts());
        Value scale =
                b.reshape(
                        b.take(
                                w.get(p + "ffn_down_exps.scale"),
                                b.reshape(r.experts(), rd[0] * rd[1])),
                        rd[0],
                        rd[1]);
        r = new Moe.Routing(b.mul(r.weights(), scale), r.experts());
        Moe.Experts gateUp = w.experts(p + "ffn_gate_up_exps.weight"); // [E, 2Fe, D]
        Value routed =
                Moe.experts(
                        b,
                        options.moe(),
                        input,
                        r,
                        gateUp.map(v -> b.sliceAxis(v, 1, 0, fe)),
                        gateUp.map(v -> b.sliceAxis(v, 1, fe, 2L * fe)),
                        w.experts(p + "ffn_down_exps.weight"),
                        rational()
                                ? (bb, g, u) -> Activations.geluMultiply(bb, g, u, true)
                                : Moe.GEGLU);
        return b.add(shared, Norm.rms(b, routed, w.get(p + "post_ffw_norm_2.weight"), eps));
    }

    /**
     * The Java model's lazy tail in a prefill: after the own-KV layers it commits the batch to the
     * f16 caches and runs the shared layers on the output row alone, which reads the batch's
     * earlier rows back from the cache (rounded to f16) and its own row in f32. Rows {@code ≠ count
     * − 1} of {@code x} ({@code [T, kvDim]}) rounded through f16, the output row kept.
     */
    private static Value lazyTail(HloBuilder b, Value x, Value count) {
        long[] d = HloBuilder.dims(x);
        Value rounded = b.convert(b.convert(x, FloatType.F16), FloatType.F32);
        Value row = b.iota(IntegerType.I32, 0, d);
        Value last = b.broadcastInDim(b.addScalar(count, -1), new long[0], d);
        return b.select(b.compare(HloBuilder.Cmp.EQ, row, last), x, rounded);
    }

    private Value attention(LlmProgram.Entry e, int l, String p, Value h, Value[] cs, Kv[] kvs) {
        HloBuilder b = e.b();
        WeightValues w = e.weights();
        float eps = c.rmsNormEps();
        int rows = e.rows(), heads = c.numberOfHeads(), hd = headSize(l), kvh = kvHeads(l);
        Map<String, Value> state = e.state();
        Value q = b.reshape(w.linear(p + "attn_q.weight", h), rows, heads, hd);
        q = Rope.neox(b, Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        if (l < ownKv) {
            Value kRaw = w.linear(p + "attn_k.weight", h);
            Value vRaw = hasV(l) ? w.linear(p + "attn_v.weight", h) : kRaw;
            Value k = b.reshape(kRaw, rows, kvh, hd);
            k = Rope.neox(b, Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
            Value v = Norm.rmsNoWeight(b, b.reshape(vRaw, rows, kvh, hd), eps);
            kvs[l] =
                    new Kv(
                            b.reshape(k, rows, kvDim(l)),
                            b.reshape(v, rows, kvDim(l)),
                            state.get(p + "key_cache"),
                            state.get(p + "value_cache"));
        }
        int src = kvSource(l);
        Kv kv = kvs[src];
        Attention.Spec spec = new Attention.Spec(heads, kvh, hd, 1f, 0, true, true);
        if (c.isSwa()[l]) {
            spec = spec.withWindow(c.slidingWindow());
        }
        if (ring(src)) {
            spec = spec.withRing();
        }
        // a shared layer writes the source's rows again into the source's entry caches: the
        // same caches as the source's own write, which is the one kept
        Value k = kv.k(), v = kv.v();
        if (l >= ownKv && e.count() != null) {
            k = lazyTail(b, k, e.count());
            v = lazyTail(b, v, e.count());
        }
        Attention.Result r =
                Attention.gqa(
                        b,
                        spec,
                        b.reshape(q, rows, queryDim(l)),
                        k,
                        v,
                        kv.keyCache(),
                        kv.valueCache(),
                        e.pos(),
                        e.count(),
                        null,
                        e.bidirectional());
        if (l < ownKv) {
            state.put(p + "key_cache", r.keyCache());
            state.put(p + "value_cache", r.valueCache());
        }
        return w.linear(p + "attn_output.weight", r.output());
    }
}
