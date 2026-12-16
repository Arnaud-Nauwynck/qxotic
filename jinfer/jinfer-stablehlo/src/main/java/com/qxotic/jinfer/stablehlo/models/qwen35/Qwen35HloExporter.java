package com.qxotic.jinfer.stablehlo.models.qwen35;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.DeltaNet;
import com.qxotic.jinfer.stablehlo.nn.Hadamard;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.LlmProgram;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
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

/**
 * Exports a Qwen3.5 model's decoder ({@code Qwen35.forward}, {@code Qwen35.forwardMedia}) as
 * StableHLO: {@code @decode} for one token and a padded {@code @prefill_<T>} per prefill bucket
 * {@code T} (reads {@code count ≤ T} tokens), see {@link ProgramManifest} for the signatures. Only
 * the {@link Qwen35.Configuration} is needed, not the weights.
 *
 * <p>Supported: dense FFN, MoE (softmax top-k routing, shared expert with input gate), full
 * attention with Q gate, per-head Q/K norm and partial NeoX RoPE, Gated DeltaNet layers with conv
 * and recurrent state. The MTP (nextn) layer of a checkpoint is exported on request ({@link
 * Options#withMtp}): every forward entry then also runs it as {@code Qwen35.synchronizeMtp} does
 * (its KV rows and the pending hidden row, state slot {@code mtp_hidden}), and {@code draft_D}
 * entries draft as {@code Qwen35.draft}; without it the program runs the {@code numberOfLayers}
 * trunk layers only. {@code score_T} entries ({@link Options#withScoreRows}) return the logits of
 * every row, for speculative verification. A non-causal checkpoint ({@code causalAttention ==
 * false}, decision checkpoints) gets bidirectional full-attention layers: like {@code Qwen35},
 * callers read a whole prompt in one call at {@code pos = 0} (the Gated DeltaNet layers stay
 * causal). A Prism checkpoint ({@link PrismRotation}, {@link Options#withRotation}) gets the inputs
 * of its folded projections rotated and its embedding rows rotated back, as {@code Qwen35} does.
 * Media rows ({@link Options#withMedia}): {@code embed_N} entries read encoder rows with their
 * M-RoPE coordinates, as {@code Qwen35.forwardMedia}, and keep the RoPE delta in the {@link
 * #ROPE_DELTA} state slot.
 */
public final class Qwen35HloExporter {

    /**
     * {@code contextCapacity}: KV cache rows (callers keep {@code pos + T ≤ contextCapacity});
     * {@code rowCounts}: one entry function per batch size, {@code decode} for 1, the padded {@code
     * prefill_<T>} otherwise; {@code weightType}: the element type of the weight arguments
     * (converted to f32 in the program); {@code moe}: how MoE layers evaluate their experts ({@link
     * Moe.Impl#AUTO}: per entry function, gather for decode, dense for large buckets); {@code
     * formats}: per weight name, a storage format overriding {@code weightType} (plan §4 {@code
     * RAW} mode: GGUF blocks passed as bytes, dequantized in the program, see {@link Quant});
     * {@code rotation}: a Prism checkpoint's folded Hadamard rotation, or {@code null}.
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Moe.Impl moe,
            Map<String, Quant.Format> formats,
            PrismRotation rotation,
            Mtp mtp,
            int[] scoreRows,
            int[] draftDepths,
            int[] embedRows) {
        public Options(int contextCapacity, int... rowCounts) {
            this(
                    contextCapacity,
                    rowCounts,
                    FloatType.F32,
                    Moe.Impl.AUTO,
                    Map.of(),
                    null,
                    null,
                    new int[0],
                    new int[0],
                    new int[0]);
        }

        public Options {
            formats = Map.copyOf(formats);
            rowCounts = rowCounts.clone();
            scoreRows = scoreRows.clone();
            draftDepths = draftDepths.clone();
            embedRows = embedRows.clone();
            if (draftDepths.length > 0 && mtp == null) {
                throw new IllegalArgumentException("draft entries need the MTP layer (withMtp)");
            }
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    impl,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        public Options withWeightType(ElementType type) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    type,
                    moe,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        /** Weights named in {@code formats} stored in that format (e.g. GGUF block bytes). */
        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        /** A Prism checkpoint's folded rotation ({@link PrismRotation#read}), or {@code null}. */
        public Options withRotation(PrismRotation rotation) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        /**
         * Exports the checkpoint's MTP layer ({@code nextn_predict_layers == 1}) with {@code
         * draftDepths} draft entries; {@code null}: the trunk only.
         */
        public Options withMtp(Mtp mtp, int... draftDepths) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        /** Padded {@code score_T} entries, one per {@code T}: the logits of every row. */
        public Options withScoreRows(int... scoreRows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        /**
         * Padded {@code embed_N} entries, one per {@code N}: media rows ({@code
         * Batch.Input.Embeddings}, {@code [N, embeddingLength]} f32) with their M-RoPE coordinates;
         * adds the {@link #ROPE_DELTA} state slot that the Java model keeps as {@code
         * State.ropeDelta}.
         */
        public Options withMedia(int... embedRows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    rotation,
                    mtp,
                    scoreRows,
                    draftDepths,
                    embedRows);
        }

        /** Whether the program reads media rows ({@link #withMedia}). */
        public boolean media() {
            return embedRows.length > 0;
        }

        /** The storage format of weight {@code name}. */
        public Quant.Format format(String name) {
            Quant.Format f = formats.get(name);
            return f != null ? f : Quant.Format.of(weightType);
        }
    }

    /**
     * Which of the MTP layer's optional tensors the checkpoint has ({@code blk.L.nextn.} {@code
     * embed_tokens}, {@code shared_head_norm}, {@code shared_head_head}); a missing one is the
     * trunk's ({@code token_embd}, {@code output_norm}, {@code output}), as {@code
     * Qwen35.loadWeights} does.
     */
    public record Mtp(boolean ownEmbedding, boolean ownHeadNorm, boolean ownHead) {
        /** Every optional tensor present. */
        public static final Mtp OWN = new Mtp(true, true, true);

        /** From the checkpoint's tensor names. */
        public static Mtp of(Qwen35.Configuration c, java.util.Set<String> tensorNames) {
            String p = "blk." + c.numberOfLayers() + ".nextn.";
            return new Mtp(
                    tensorNames.contains(p + "embed_tokens.weight"),
                    tensorNames.contains(p + "shared_head_norm.weight"),
                    tensorNames.contains(p + "shared_head_head.weight"));
        }
    }

    /**
     * The state slot of the MTP layer's pending hidden row ({@code Qwen35.State.pendingHidden}).
     */
    public static final String MTP_HIDDEN = "mtp_hidden";

    /**
     * The state slot of the M-RoPE delta ({@code Qwen35.State.ropeDelta}, {@code tensor<1xi32>}):
     * RoPE positions minus cache positions, moved by media rows whose coordinates advance the
     * position by more or less than their count. Present with media entries only.
     */
    public static final String ROPE_DELTA = "rope_delta";

    /** M-RoPE coordinates per media row: temporal, height, width. */
    public static final int MEDIA_COORDS = 3;

    private final Qwen35.Configuration c;
    private final Options options;
    private final int mtpLayer;
    private final int qDim, kvDim, convChannels, headVDim;

    private Qwen35HloExporter(Qwen35.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.qDim = c.numberOfHeads() * c.headSize();
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
        this.headVDim = c.ssmInnerSize() / c.ssmTimeStepRank();
        this.convChannels = c.ssmInnerSize() + 2 * c.ssmGroupCount() * c.ssmStateSize();
        this.mtpLayer = options.mtp() == null ? -1 : c.numberOfLayers();
        if (options.mtp() != null && c.nextnPredictLayers() != 1) {
            throw new IllegalArgumentException("no MTP layer in this configuration");
        }
        if (options.rotation() != null && c.expertCount() > 0) {
            throw new UnsupportedOperationException("a Hadamard-folded MoE checkpoint");
        }
        if (c.ssmStateSize() != headVDim) {
            throw new UnsupportedOperationException(
                    "ssm state size " + c.ssmStateSize() + " != head size " + headVDim);
        }
    }

    /** The program and its manifest. */
    public static ExportedModel export(Qwen35.Configuration c, Options options) {
        return new Qwen35HloExporter(c, options).build();
    }

    private ExportedModel build() {
        List<Slot> weights = weightSlots();
        List<Slot> state = stateSlots();
        return LlmProgram.export(
                c.expertCount() > 0 ? "qwen35moe" : "qwen35",
                options.contextCapacity(),
                new LlmProgram.Entries(
                        options.rowCounts(),
                        options.scoreRows(),
                        options.draftDepths(),
                        options.embedRows(),
                        c.embeddingLength(),
                        MEDIA_COORDS),
                weights,
                state,
                options::format,
                this::body,
                this::draft);
    }

    // ------------------------------------------------------------ manifest

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private List<Slot> weightSlots() {
        int dim = c.embeddingLength();
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output_norm.weight", dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            layerSlots(s, l);
        }
        if (mtpLayer >= 0) {
            layerSlots(s, mtpLayer);
            String p = "blk." + mtpLayer + ".nextn.";
            s.add(slot(p + "enorm.weight", dim));
            s.add(slot(p + "hnorm.weight", dim));
            s.add(slot(p + "eh_proj.weight", dim, 2L * dim));
            Mtp m = options.mtp();
            if (m.ownEmbedding()) {
                s.add(slot(p + "embed_tokens.weight", c.vocabularySize(), dim));
            }
            if (m.ownHeadNorm()) {
                s.add(slot(p + "shared_head_norm.weight", dim));
            }
            if (m.ownHead()) {
                s.add(slot(p + "shared_head_head.weight", c.vocabularySize(), dim));
            }
        }
        return s;
    }

    private void layerSlots(List<Slot> s, int l) {
        int dim = c.embeddingLength();
        String p = "blk." + l + ".";
        s.add(slot(p + "attn_norm.weight", dim));
        s.add(slot(p + "post_attention_norm.weight", dim));
        if (c.isFullAttention()[l]) {
            s.add(slot(p + "attn_q.weight", 2L * qDim, dim));
            s.add(slot(p + "attn_k.weight", kvDim, dim));
            s.add(slot(p + "attn_v.weight", kvDim, dim));
            s.add(slot(p + "attn_output.weight", dim, qDim));
            s.add(slot(p + "attn_q_norm.weight", c.headSize()));
            s.add(slot(p + "attn_k_norm.weight", c.headSize()));
        } else {
            int hs = c.ssmTimeStepRank();
            s.add(slot(p + "attn_qkv.weight", convChannels, dim));
            s.add(slot(p + "attn_gate.weight", c.ssmInnerSize(), dim));
            s.add(slot(p + "ssm_alpha.weight", hs, dim));
            s.add(slot(p + "ssm_beta.weight", hs, dim));
            s.add(slot(p + "ssm_out.weight", dim, c.ssmInnerSize()));
            s.add(slot(p + "ssm_conv1d.weight", convChannels, c.ssmConvKernel()));
            s.add(slot(p + "ssm_a", hs));
            s.add(slot(p + "ssm_dt.bias", hs));
            s.add(slot(p + "ssm_norm.weight", headVDim));
        }
        if (c.expertCount() > 0) {
            int e = c.expertCount(), fe = c.expertFeedForwardLength();
            s.add(slot(p + "ffn_gate_inp.weight", e, dim));
            s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
            s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
            s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
            int fs = c.expertSharedFeedForwardLength();
            if (fs > 0) {
                s.add(slot(p + "ffn_gate_shexp.weight", fs, dim));
                s.add(slot(p + "ffn_up_shexp.weight", fs, dim));
                s.add(slot(p + "ffn_down_shexp.weight", dim, fs));
                s.add(slot(p + "ffn_gate_inp_shexp.weight", dim));
            }
        } else {
            s.add(slot(p + "ffn_gate.weight", c.hiddenDim(), dim));
            s.add(slot(p + "ffn_up.weight", c.hiddenDim(), dim));
            s.add(slot(p + "ffn_down.weight", dim, c.hiddenDim()));
        }
    }

    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isFullAttention()[l]) {
                TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), kvDim);
                s.add(new Slot(p + "key_cache", cache));
                s.add(new Slot(p + "value_cache", cache));
            } else {
                int hs = c.ssmTimeStepRank();
                s.add(
                        new Slot(
                                p + "conv_state",
                                TensorType.of(FloatType.F32, c.ssmConvKernel() - 1, convChannels)));
                s.add(
                        new Slot(
                                p + "recurrent_state",
                                TensorType.of(FloatType.F32, hs, headVDim, headVDim)));
            }
        }
        if (mtpLayer >= 0) {
            TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), kvDim);
            s.add(new Slot("blk." + mtpLayer + ".key_cache", cache));
            s.add(new Slot("blk." + mtpLayer + ".value_cache", cache));
            s.add(new Slot(MTP_HIDDEN, TensorType.of(FloatType.F32, 1, c.embeddingLength())));
        }
        if (options.media()) {
            s.add(new Slot(ROPE_DELTA, TensorType.of(IntegerType.I32, 1)));
        }
        return s;
    }

    // ------------------------------------------------------------ forward

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues wv = e.weights();
        Map<String, Value> state = e.state();
        Value tokens = e.tokens(), pos = e.pos(), count = e.count();
        int rows = e.rows();
        float eps = c.rmsNormEps();

        Value x;
        Value mtpEmbedding = null;
        Value[] cs;
        if (e.embedding()) {
            // Qwen35.forwardMedia: each row is its own embedding (no rotation), for the trunk
            // and the MTP layer alike; M-RoPE at (pos + delta + coordinate) per section
            x = e.embeddings();
            if (mtpLayer >= 0) {
                String p = "blk." + mtpLayer + ".nextn.";
                mtpEmbedding = Norm.rms(b, x, wv.get(p + "enorm.weight"), eps);
            }
            Value delta = state.get(ROPE_DELTA);
            Value base = b.add(pos, b.reshape(delta));
            Value coords =
                    b.add(e.coords(), b.broadcastInDim(base, new long[0], rows, MEDIA_COORDS));
            cs = mropeCosSin(b, coords);
            // delta += advance − count
            state.put(ROPE_DELTA, b.add(delta, b.reshape(b.sub(e.advance(), count), 1)));
        } else {
            x = wv.rows("token_embd.weight", tokens);
            // Qwen35.mtpInputs: the MTP layer's embedding half, from the unrotated rows
            mtpEmbedding = mtpLayer >= 0 ? mtpEmbedding(b, wv, tokens) : null;
            if (options.rotation() != null) {
                PrismRotation r = options.rotation();
                x = Hadamard.inverse(b, x, r.factor(c.embeddingLength()), r.block());
            }
            cs = cosSin(b, ropePositions(b, state, e.positions()));
        }

        for (int l = 0; l < c.numberOfLayers(); l++) {
            x = layer(b, wv, state, l, x, cs, pos, count, rows);
        }
        Value target = Norm.rms(b, x, wv.get("output_norm.weight"), eps);
        if (mtpLayer >= 0) {
            // Qwen35.synchronizeMtp: row t pairs token t with the target hidden of row t − 1
            Value pending = state.get(MTP_HIDDEN);
            Value previous =
                    rows == 1
                            ? pending
                            : b.concatenate(0, pending, b.sliceAxis(target, 0, 0, rows - 1));
            Value in = mtpInput(b, wv, mtpEmbedding, previous);
            layer(b, wv, state, mtpLayer, in, cs, pos, count, rows);
            state.put(MTP_HIDDEN, e.lastRealRow(target));
        }
        return wv.linear("output.weight", folded(b, e.lastRow(target), c.embeddingLength()));
    }

    /**
     * {@code Qwen35.draft}: {@code depth} greedy steps of the MTP layer from the pending hidden row
     * and the seed token, each at the next position (its KV row written there).
     */
    private Value draft(LlmProgram.Entry e, int depth) {
        HloBuilder b = e.b();
        WeightValues wv = e.weights();
        Map<String, Value> state = e.state();
        float eps = c.rmsNormEps();
        String p = "blk." + mtpLayer + ".nextn.";
        Mtp m = options.mtp();
        String headNorm = m.ownHeadNorm() ? p + "shared_head_norm.weight" : "output_norm.weight";
        String head = m.ownHead() ? p + "shared_head_head.weight" : "output.weight";
        Value hidden = state.get(MTP_HIDDEN);
        Value token = e.tokens();
        Value[] drafted = new Value[depth];
        for (int i = 0; i < depth; i++) {
            Value pos = i == 0 ? e.pos() : b.addScalar(e.pos(), i);
            Value[] cs = cosSin(b, ropePositions(b, state, b.reshape(pos, 1)));
            Value in = mtpInput(b, wv, mtpEmbedding(b, wv, token), hidden);
            Value y = layer(b, wv, state, mtpLayer, in, cs, pos, null, 1);
            hidden = Norm.rms(b, y, wv.get(headNorm), eps);
            token = argmax(b, wv.linear(head, hidden));
            drafted[i] = token;
        }
        return depth == 1 ? drafted[0] : b.concatenate(0, drafted);
    }

    /**
     * The first index of the largest value of {@code logits} ({@code [1, V]}), as {@code
     * Ops.argmax}.
     */
    private static Value argmax(HloBuilder b, Value logits) {
        long v = HloBuilder.dims(logits)[1];
        Value max = b.broadcastInDim(b.reduceMax(logits, 1), new long[] {0}, 1, v);
        Value index = b.iota(IntegerType.I32, 1, 1, v);
        Value candidates =
                b.select(b.compare(HloBuilder.Cmp.EQ, logits, max), index, b.splatLike(index, v));
        return b.reduce(candidates, v, "minimum", 1);
    }

    /** The MTP layer's normed embedding half for {@code tokens}. */
    private Value mtpEmbedding(HloBuilder b, WeightValues wv, Value tokens) {
        String p = "blk." + mtpLayer + ".nextn.";
        String table =
                options.mtp().ownEmbedding() ? p + "embed_tokens.weight" : "token_embd.weight";
        return Norm.rms(b, wv.rows(table, tokens), wv.get(p + "enorm.weight"), c.rmsNormEps());
    }

    /** {@code eh_proj · [embedding; hnorm(hidden)]}: the MTP layer's residual input. */
    private Value mtpInput(HloBuilder b, WeightValues wv, Value embedding, Value hidden) {
        String p = "blk." + mtpLayer + ".nextn.";
        Value h = Norm.rms(b, hidden, wv.get(p + "hnorm.weight"), c.rmsNormEps());
        return wv.linear(p + "eh_proj.weight", b.concatenate(1, embedding, h));
    }

    private Rope.Tables ropeTables() {
        int ropeDim = c.ropeDimensionCount();
        return Rope.Tables.of(RoPE.plain(ropeDim, c.ropeTheta()), ropeDim / 2);
    }

    private Value[] cosSin(HloBuilder b, Value positions) {
        return Rope.cosSin(b, positions, ropeTables());
    }

    /** Cache positions {@code [T]} shifted by the M-RoPE delta, when the program has one. */
    private Value ropePositions(HloBuilder b, Map<String, Value> state, Value positions) {
        if (!options.media()) {
            return positions;
        }
        long t = HloBuilder.dims(positions)[0];
        return b.add(positions, b.broadcastInDim(b.reshape(state.get(ROPE_DELTA)), new long[0], t));
    }

    /**
     * cos / sin {@code [T, lanes]} for absolute M-RoPE coordinates {@code [T, 3]}: lane {@code j}
     * reads the coordinate of its section, as {@code Qwen35.fillMediaRope} (interleaved sections:
     * {@code j % 3 == 1} below {@code 3·sections[1]} is height, {@code j % 3 == 2} below {@code
     * 3·sections[2]} is width, any other lane temporal).
     */
    private Value[] mropeCosSin(HloBuilder b, Value coords) {
        Rope.Tables tables = ropeTables();
        int lanes = tables.lanes();
        int[] section = c.ropeDimensionSections();
        int[] laneSection = new int[lanes];
        for (int lane = 0; lane < lanes; lane++) {
            laneSection[lane] =
                    lane % 3 == 1 && lane < section[1] * 3
                            ? 1
                            : lane % 3 == 2 && lane < section[2] * 3 ? 2 : 0;
        }
        return Rope.cosSinSections(b, coords, laneSection, tables);
    }

    /** {@code Qwen35.decoderBlock}: layer {@code l} on the residual {@code x}. */
    private Value layer(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            int l,
            Value x,
            Value[] cs,
            Value pos,
            Value count,
            int rows) {
        float eps = c.rmsNormEps();
        String p = "blk." + l + ".";
        Value h = Norm.rms(b, x, wv.get(p + "attn_norm.weight"), eps);
        Value branch =
                c.isFullAttention()[l]
                        ? attention(b, wv, state, p, h, cs, pos, count, rows)
                        : delta(b, wv, state, p, h, count);
        x = b.add(x, branch);
        h = Norm.rms(b, x, wv.get(p + "post_attention_norm.weight"), eps);
        return b.add(x, ffn(b, wv, p, h));
    }

    private Value ffn(HloBuilder b, WeightValues wv, String p, Value h) {
        if (c.expertCount() == 0) {
            Value hf = folded(b, h, c.embeddingLength());
            Value g = wv.linear(p + "ffn_gate.weight", hf);
            Value u = wv.linear(p + "ffn_up.weight", hf);
            return wv.linear(p + "ffn_down.weight", folded(b, b.mul(b.silu(g), u), c.hiddenDim()));
        }
        Moe.Routing r = Moe.route(b, h, wv.get(p + "ffn_gate_inp.weight"), c.expertUsedCount());
        Value y =
                Moe.experts(
                        b,
                        options.moe(),
                        h,
                        r,
                        wv.experts(p + "ffn_gate_exps.weight"),
                        wv.experts(p + "ffn_up_exps.weight"),
                        wv.experts(p + "ffn_down_exps.weight"));
        if (c.expertSharedFeedForwardLength() == 0) {
            return y;
        }
        // As in Qwen4: the shared expert's projections go through WeightValues.linear, tiled at
        // decode, and never `x · Wᵀ` on a whole decoded weight, which XLA CPU transposes per call.
        // No Hadamard fold here: a Prism rotation is refused for MoE checkpoints.
        Value g = wv.linear(p + "ffn_gate_shexp.weight", h);
        Value u = wv.linear(p + "ffn_up_shexp.weight", h);
        Value ys = wv.linear(p + "ffn_down_shexp.weight", b.mul(b.silu(g), u));
        return b.add(y, Moe.gateShared(b, h, ys, wv.get(p + "ffn_gate_inp_shexp.weight")));
    }

    private Value attention(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            String p,
            Value h,
            Value[] cs,
            Value pos,
            Value count,
            int rows) {
        int heads = c.numberOfHeads(), kvHeads = c.numberOfKeyValueHeads(), hd = c.headSize();
        float eps = c.rmsNormEps();
        // per head [Q(hd), gate(hd)]
        Value hf = folded(b, h, c.embeddingLength());
        Value packed = b.reshape(wv.linear(p + "attn_q.weight", hf), rows, heads, 2, hd);
        Value q = b.reshape(b.sliceAxis(packed, 2, 0, 1), rows, heads, hd);
        Value gate = b.reshape(b.sliceAxis(packed, 2, 1, 2), rows, qDim);
        Value k = b.reshape(wv.linear(p + "attn_k.weight", hf), rows, kvHeads, hd);
        Value v = wv.linear(p + "attn_v.weight", hf);
        q = Rope.neox(b, Norm.rms(b, q, wv.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, wv.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Attention.Result r =
                Attention.gqa(
                        b,
                        c.causalAttention()
                                ? Attention.Spec.causal(heads, kvHeads, hd)
                                : Attention.Spec.causal(heads, kvHeads, hd).bidirectional(),
                        b.reshape(q, rows, qDim),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        pos,
                        count);
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        Value gated = b.mul(r.output(), b.logistic(gate));
        return wv.linear(p + "attn_output.weight", folded(b, gated, qDim));
    }

    private Value delta(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            String p,
            Value h,
            Value count) {
        DeltaNet.Spec s =
                new DeltaNet.Spec(
                        c.ssmGroupCount(),
                        c.ssmTimeStepRank(),
                        headVDim,
                        c.ssmConvKernel(),
                        c.rmsNormEps());
        Value hf = folded(b, h, c.embeddingLength());
        Value qkv = wv.linear(p + "attn_qkv.weight", hf);
        Value z = wv.linear(p + "attn_gate.weight", hf);
        Value alpha = wv.linear(p + "ssm_alpha.weight", h);
        Value beta = wv.linear(p + "ssm_beta.weight", h);
        Value taps = b.convert(wv.get(p + "ssm_conv1d.weight"), FloatType.F32);
        Value[] conv = DeltaNet.causalConvSilu(b, qkv, taps, state.get(p + "conv_state"), count);
        Value[] qkvh = DeltaNet.prepareQkv(b, s, conv[0]);
        Value[] gates =
                DeltaNet.gates(
                        b,
                        alpha,
                        beta,
                        b.convert(wv.get(p + "ssm_dt.bias"), FloatType.F32),
                        b.convert(wv.get(p + "ssm_a"), FloatType.F32));
        Value[] scan =
                DeltaNet.scan(
                        b,
                        qkvh[0],
                        qkvh[1],
                        qkvh[2],
                        gates[0],
                        gates[1],
                        state.get(p + "recurrent_state"),
                        count);
        state.put(p + "conv_state", conv[1]);
        state.put(p + "recurrent_state", scan[1]);
        Value out =
                DeltaNet.postNorm(
                        b,
                        scan[0],
                        z,
                        b.convert(wv.get(p + "ssm_norm.weight"), FloatType.F32),
                        c.rmsNormEps());
        PrismRotation r = options.rotation();
        if (r != null) {
            int inner = c.ssmInnerSize();
            out =
                    r.repeats() > 1
                            ? Hadamard.forwardGrouped(
                                    b,
                                    out,
                                    r.factor(inner),
                                    r.block(),
                                    headVDim,
                                    c.ssmGroupCount(),
                                    r.repeats())
                            : Hadamard.forward(b, out, r.factor(inner), r.block());
        }
        return wv.linear(p + "ssm_out.weight", out);
    }

    /** The input of a folded projection: {@code x} itself, or {@code H·(D·x)} for Prism. */
    private Value folded(HloBuilder b, Value x, int width) {
        PrismRotation r = options.rotation();
        return r == null ? x : Hadamard.forward(b, x, r.factor(width), r.block());
    }
}
