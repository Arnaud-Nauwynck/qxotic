package com.qxotic.jinfer.stablehlo.models.qwen4exp;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.qwen4exp.Qwen4Exp;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Attention;
import com.qxotic.jinfer.stablehlo.nn.DeltaNet;
import com.qxotic.jinfer.stablehlo.nn.HyperConnections;
import com.qxotic.jinfer.stablehlo.nn.HyperConnections.Layout;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Ple;
import com.qxotic.jinfer.stablehlo.nn.Qsa;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints.Part;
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
 * Exports a Qwen4 ({@code qwen4exp}) model's text trunk ({@code Qwen4Exp.decode}) as StableHLO:
 * {@code @decode} and padded {@code @prefill_<T>} entries ({@link LlmProgram}). Only the {@link
 * Qwen4Exp.Configuration} (and which optional tensors the GGUF has, {@link Options#withTensors}) is
 * needed, not the weights.
 *
 * <p>The residual is {@code hc} streams ({@link HyperConnections}): every sub-block reads one mixed
 * stream and its output is combined back into each; the head mixer {@code output_hc} is the output
 * norm. Layers: Gated DeltaNet ({@link DeltaNet}, sigmoid output gate) or gated full attention (Q
 * gate, per-head Q/K norm, NeoX RoPE, f16 KV cache, as Qwen3.5); every FFN is softmax top-k MoE
 * plus a gated shared expert. One recurrent layer takes the n-gram per-layer embeddings ({@link
 * Ple}).
 *
 * <p>QSA layers ({@code compress_ratios[l] > 0}) keep the indexer cache ({@code blk.l.index_cache})
 * and, when {@code contextCapacity} exceeds the dense prefix ({@code indexer_top_k + pool − 1}),
 * attend the cells their indexer selects ({@link Qsa}; tied pool scores at the cut may select
 * otherwise than the Java model's heap, see there).
 *
 * <p>The draft block of the {@code mtp-*.gguf} sidecar is exported on request ({@link
 * Options#withMtp}): one more attention layer {@code blk.N} (QSA when the sidecar says so) with its
 * own token embedding and output head, slots {@link #MTP_TOKEN_EMBD} / {@link #MTP_OUTPUT} (the
 * sidecar's {@code token_embd.weight} / {@code output.weight}, whose names collide with the
 * trunk's). Every forward entry then also runs it as {@code Qwen4Exp.synchronizeMtp} does (its
 * caches and the pending wide residual, state slot {@link #MTP_HIDDEN}), and {@code draft_D}
 * entries draft as {@code Qwen4Exp.draft}. {@code score_T} entries ({@link Options#withScoreRows})
 * return the logits of every row.
 *
 * <p>Media rows are exported on request ({@link Options#withMedia}): {@code embed_N} entries read
 * encoder rows at their 3D M-RoPE coordinates ({@code Qwen4Exp.forwardMedia}); the rows hash as
 * {@code ple.image_token_id} in the PLE and enter the draft block as given. The program then keeps
 * the M-RoPE delta ({@link #ROPE_DELTA}) and every cell's 3D position ({@link #CELL_POSITION}), to
 * which a QSA pool's key rotates (its first cell's).
 */
public final class Qwen4ExpHloExporter {

    /** The state slot of the PLE n-gram window ({@code [ngram − 1]} i32). */
    public static final String PLE_WINDOW = "ple_window";

    /** The state slot of the PLE conv history ({@code [(K − 1)·ngram, hc·dim]} f32). */
    public static final String PLE_HISTORY = "ple_history";

    /** The state slot of the M-RoPE delta ({@code [1]} i32, {@code State.ropeDelta}). */
    public static final String ROPE_DELTA = "rope_delta";

    /** The state slot of every cell's 3D position ({@code [Ctx, 3]} i32, {@code cellPosition}). */
    public static final String CELL_POSITION = "cell_position";

    /** M-RoPE coordinates per media row: temporal, height, width. */
    public static final int MEDIA_COORDS = 3;

    /** The state slot of the draft block's pending row: the trunk's last wide residual. */
    public static final String MTP_HIDDEN = "mtp_hidden";

    /** The slot of the draft sidecar's {@code token_embd.weight}. */
    public static final String MTP_TOKEN_EMBD = "mtp:token_embd.weight";

    /** The slot of the draft sidecar's {@code output.weight} (tied: its token embedding). */
    public static final String MTP_OUTPUT = "mtp:output.weight";

    /** Slot fallbacks of a Qwen4 program: the tied heads of the trunk and of the sidecar. */
    public static final Map<String, String> WEIGHT_FALLBACKS =
            Map.of("output.weight", "token_embd.weight", MTP_OUTPUT, MTP_TOKEN_EMBD);

    /**
     * The draft sidecar's block: {@code indexed} when its attention is QSA ({@code
     * compress_ratios[N] > 0} in the sidecar).
     */
    public record Mtp(boolean indexed) {}

    /**
     * Tensors of the sidecar under their slot names: {@code token_embd.weight} and {@code
     * output.weight} prefixed {@code mtp:}, {@code blk.*} as they are (the trunk has no {@code
     * blk.N}).
     */
    public static <T> Map<String, T> sidecarTensors(Map<String, T> sidecar) {
        Map<String, T> out = new java.util.LinkedHashMap<>();
        sidecar.forEach(
                (name, v) -> {
                    if (name.startsWith("blk.")) {
                        out.put(name, v);
                    } else if (name.equals("token_embd.weight") || name.equals("output.weight")) {
                        out.put("mtp:" + name, v);
                    }
                });
        return out;
    }

    /**
     * {@code contextCapacity}: KV cache rows; {@code rowCounts}: one entry function per batch size
     * ({@code decode} for 1, padded {@code prefill_<T>} otherwise); {@code weightType}: the element
     * type of the weight arguments; {@code moe}: how MoE layers evaluate their experts; {@code
     * formats}: per weight name, a storage format overriding {@code weightType}; {@code tensors}:
     * the GGUF's tensor names, to pick merged or separate projections and the optional PLE scale
     * ({@code null}: merged projections, no scale).
     */
    public record Options(
            int contextCapacity,
            int[] rowCounts,
            ElementType weightType,
            Moe.Impl moe,
            Map<String, Quant.Format> formats,
            Set<String> tensors,
            Mtp mtp,
            int[] draftDepths,
            int[] scoreRows,
            int[] embedRows,
            long pleRows) {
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
                    new int[0],
                    0);
        }

        public Options {
            formats = Map.copyOf(formats);
            rowCounts = rowCounts.clone();
            tensors = tensors == null ? null : Set.copyOf(tensors);
            draftDepths = draftDepths.clone();
            scoreRows = scoreRows.clone();
            embedRows = embedRows.clone();
            if (draftDepths.length > 0 && mtp == null) {
                throw new IllegalArgumentException("draft entries need the draft block (withMtp)");
            }
        }

        public Options withWeightType(ElementType type) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    type,
                    moe,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        public Options withMoe(Moe.Impl impl) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    impl,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        /** Weights named in {@code formats} stored in that format (e.g. GGUF block bytes). */
        public Options withFormats(Map<String, Quant.Format> formats) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        /** The GGUF's tensor names: merged or separate projections, optional tensors. */
        public Options withTensors(Set<String> names) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    names,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        /**
         * Exports the sidecar's draft block with {@code draftDepths} draft entries; {@code null}:
         * the trunk only.
         */
        public Options withMtp(Mtp mtp, int... draftDepths) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        /** Padded {@code score_T} entries, one per {@code T}: the logits of every row. */
        public Options withScoreRows(int... scoreRows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        /**
         * Padded {@code embed_N} entries, one per {@code N}: media rows ({@code
         * Batch.Input.Embeddings}) with their M-RoPE coordinates; adds the {@link #ROPE_DELTA} and
         * {@link #CELL_POSITION} state slots ({@code State.ropeDelta}, {@code State.cellPosition}).
         */
        public Options withMedia(int... embedRows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    pleRows);
        }

        /**
         * The GGUF's {@code per_layer_token_embd} row count, at least the configuration's head
         * ranges: llama.cpp accepts a padded table ({@code qwen4exp.cpp:209}), so the raw slot must
         * match the stored rows; {@code 0}: exactly the head ranges.
         */
        public Options withPleRows(long rows) {
            return new Options(
                    contextCapacity,
                    rowCounts,
                    weightType,
                    moe,
                    formats,
                    tensors,
                    mtp,
                    draftDepths,
                    scoreRows,
                    embedRows,
                    rows);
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

        /** Whether the checkpoint has {@code name}; without tensor names: {@code otherwise}. */
        boolean has(String name, boolean otherwise) {
            return tensors == null ? otherwise : tensors.contains(name);
        }
    }

    private final Qwen4Exp.Configuration c;
    private final Options options;
    private final int dim, wide, qDim, kvDim, convChannels, headVDim;
    private final HyperConnections.Spec hc;
    private final Ple.Spec ple;
    private final boolean pleScaled;
    private final Qsa.Spec qsa;

    /** Whether a QSA row can lie past the dense prefix: the program then selects cells. */
    private final boolean selects;

    /** The draft block's layer index ({@code N}), {@code -1} without it. */
    private final int mtpLayer;

    private Qwen4ExpHloExporter(Qwen4Exp.Configuration c, Options options) {
        this.c = c;
        this.options = options;
        this.dim = c.embeddingLength();
        this.wide = c.hcCount() * dim;
        this.qDim = c.numberOfHeads() * c.headSize();
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
        this.headVDim = c.ssmInnerSize() / c.ssmTimeStepRank();
        this.convChannels = c.ssmInnerSize() + 2 * c.ssmGroupCount() * c.ssmStateSize();
        this.hc = new HyperConnections.Spec(c.hcCount(), dim, c.hcLowRank(), c.rmsNormEps());
        if (c.ssmStateSize() != headVDim) {
            throw new UnsupportedOperationException(
                    "ssm state size " + c.ssmStateSize() + " != head size " + headVDim);
        }
        this.qsa =
                c.poolSize() == 0
                        ? null
                        : new Qsa.Spec(
                                c.indexerHeadCount(),
                                c.indexerKeyLength(),
                                c.poolSize(),
                                c.indexerTopK(),
                                c.rmsNormEps());
        this.selects = qsa != null && options.contextCapacity() > qsa.denseRows();
        this.mtpLayer = options.mtp() == null ? -1 : c.numberOfLayers();
        if (options.mtp() != null && options.mtp().indexed() && qsa == null) {
            throw new IllegalArgumentException("a QSA draft block needs the trunk's pool size");
        }
        if (c.pleLayer() >= 0) {
            int heads = (c.pleNgramSize() - 1) * c.pleHeadsPerNgram();
            if ((long) heads * c.pleHeadDim() != dim) {
                throw new UnsupportedOperationException(
                        "PLE heads × head dim "
                                + heads
                                + " × "
                                + c.pleHeadDim()
                                + " != embedding length "
                                + dim);
            }
            this.ple =
                    new Ple.Spec(
                            c.pleNgramSize(),
                            c.pleHeadsPerNgram(),
                            c.pleMultipliers().clone(),
                            c.pleHeadOffsets().clone(),
                            c.pleHeadVocabSizes().clone(),
                            c.pleEosToken(),
                            c.pleHeadDim(),
                            c.pleConvKernel(),
                            hc);
            this.pleScaled = options.has("per_layer_token_embd.scale", false);
        } else {
            this.ple = null;
            this.pleScaled = false;
        }
    }

    /** {@code Qwen4Exp.Configuration.denseRows}: positions every QSA row attends whole. */
    public static int denseRows(Qwen4Exp.Configuration c) {
        return c.poolSize() == 0 ? Integer.MAX_VALUE : c.indexerTopK() + c.poolSize() - 1;
    }

    /** The program and its manifest. */
    public static ExportedModel export(Qwen4Exp.Configuration c, Options options) {
        return new Qwen4ExpHloExporter(c, options).build();
    }

    private ExportedModel build() {
        return LlmProgram.export(
                "qwen4exp",
                options.contextCapacity(),
                new LlmProgram.Entries(
                        options.rowCounts(),
                        options.scoreRows(),
                        options.draftDepths(),
                        options.embedRows(),
                        dim,
                        MEDIA_COORDS),
                weightSlots(),
                stateSlots(),
                options::format,
                this::body,
                options.draftDepths().length == 0 ? null : this::draft);
    }

    // ------------------------------------------------------------ manifest

    private Slot slot(String name, long... dims) {
        return LlmProgram.weightSlot(options::format, name, dims);
    }

    private Layout mixerLayout(String prefix) {
        return options.has(prefix + "_down_inject.weight", true) ? Layout.MERGED : Layout.SEPARATE;
    }

    private boolean merged(String prefix, String name) {
        return options.has(prefix + name + ".weight", true);
    }

    private List<Slot> weightSlots() {
        List<Slot> s = new ArrayList<>();
        s.add(slot("token_embd.weight", c.vocabularySize(), dim));
        s.add(slot("output.weight", c.vocabularySize(), dim));
        mixerSlots(s, "output_hc", Layout.HEAD);
        if (ple != null) {
            long rows = 0;
            for (int h = 0; h < ple.heads(); h++) {
                rows = Math.max(rows, (long) ple.offsets()[h] + ple.vocabs()[h]);
            }
            rows = Math.max(rows, options.pleRows());
            s.add(slot("per_layer_token_embd.weight", rows, ple.headDim()));
            if (pleScaled) {
                s.add(slot("per_layer_token_embd.scale", 1));
            }
        }
        for (int l = 0; l < c.numberOfLayers(); l++) {
            layerSlots(s, l, c.isRecurrent()[l], c.compressRatios()[l] > 0);
        }
        if (mtpLayer >= 0) {
            String p = "blk." + mtpLayer + ".";
            s.add(slot(MTP_TOKEN_EMBD, c.vocabularySize(), dim));
            s.add(slot(MTP_OUTPUT, c.vocabularySize(), dim));
            s.add(slot(p + "nextn.eh_proj.weight", dim, 2L * dim));
            s.add(slot(p + "nextn.enorm.weight", dim));
            s.add(slot(p + "nextn.hnorm.weight", wide));
            mixerSlots(s, p + "nextn.hc_head", Layout.HEAD);
            layerSlots(s, mtpLayer, false, options.mtp().indexed());
        }
        return s;
    }

    private void mixerSlots(List<Slot> s, String p, Layout layout) {
        s.add(slot(p + "_norm.weight", wide));
        switch (layout) {
            case MERGED -> s.add(slot(p + "_down_inject.weight", hc.lowRank() + c.hcCount(), wide));
            case SEPARATE -> {
                s.add(slot(p + "_down.weight", hc.lowRank(), wide));
                s.add(slot(p + "_inject.weight", c.hcCount(), wide));
            }
            case HEAD -> s.add(slot(p + "_down.weight", hc.lowRank(), wide));
        }
        s.add(slot(p + "_up.weight", wide, hc.lowRank()));
    }

    private void layerSlots(List<Slot> s, int l, boolean recurrent, boolean indexed) {
        String p = "blk." + l + ".";
        mixerSlots(s, p + "hc_attn", mixerLayout(p + "hc_attn"));
        mixerSlots(s, p + "hc_ffn", mixerLayout(p + "hc_ffn"));
        if (recurrent) {
            int hs = c.ssmTimeStepRank(), inner = c.ssmInnerSize();
            if (merged(p, "attn_qkv_gate")) {
                s.add(slot(p + "attn_qkv_gate.weight", convChannels + inner, dim));
            } else {
                s.add(slot(p + "attn_qkv.weight", convChannels, dim));
                s.add(slot(p + "attn_gate.weight", inner, dim));
            }
            if (merged(p, "ssm_beta_alpha")) {
                s.add(slot(p + "ssm_beta_alpha.weight", 2L * hs, dim));
            } else {
                s.add(slot(p + "ssm_beta.weight", hs, dim));
                s.add(slot(p + "ssm_alpha.weight", hs, dim));
            }
            s.add(slot(p + "ssm_conv1d.weight", convChannels, c.ssmConvKernel()));
            s.add(slot(p + "ssm_dt.bias", hs));
            s.add(slot(p + "ssm_a", hs));
            s.add(slot(p + "ssm_norm.weight", headVDim));
            s.add(slot(p + "ssm_out.weight", dim, inner));
        } else {
            s.add(slot(p + "attn_q.weight", 2L * qDim, dim));
            s.add(slot(p + "attn_k.weight", kvDim, dim));
            s.add(slot(p + "attn_v.weight", kvDim, dim));
            s.add(slot(p + "attn_output.weight", dim, qDim));
            s.add(slot(p + "attn_q_norm.weight", c.headSize()));
            s.add(slot(p + "attn_k_norm.weight", c.headSize()));
            if (indexed) {
                int w = c.indexerKeyLength();
                s.add(slot(p + "indexer.k_proj.weight", w, dim));
                s.add(slot(p + "indexer.k_norm.weight", w));
                if (selects) {
                    s.add(slot(p + "indexer.q_proj.weight", (long) c.indexerHeadCount() * w, dim));
                    s.add(slot(p + "indexer.q_norm.weight", w));
                }
            }
        }
        if (l == c.pleLayer()) {
            s.add(slot(p + "ple_key.weight", wide, dim));
            s.add(slot(p + "ple_value.weight", dim, dim));
            s.add(slot(p + "ple_norm_key.weight", wide));
            s.add(slot(p + "ple_norm_query.weight", wide));
            s.add(slot(p + "ple_norm_conv.weight", wide));
            s.add(slot(p + "ple_conv1d.weight", wide, c.pleConvKernel()));
        }
        int e = c.expertCount(), fe = c.expertFeedForwardLength();
        int fs = c.expertSharedFeedForwardLength();
        s.add(slot(p + "ffn_gate_inp.weight", e, dim));
        s.add(slot(p + "ffn_gate_exps.weight", e, fe, dim));
        s.add(slot(p + "ffn_up_exps.weight", e, fe, dim));
        s.add(slot(p + "ffn_down_exps.weight", e, dim, fe));
        s.add(slot(p + "ffn_gate_shexp.weight", fs, dim));
        s.add(slot(p + "ffn_up_shexp.weight", fs, dim));
        s.add(slot(p + "ffn_down_shexp.weight", dim, fs));
        s.add(slot(p + "ffn_gate_inp_shexp.weight", dim));
    }

    private List<Slot> stateSlots() {
        List<Slot> s = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isRecurrent()[l]) {
                s.add(
                        new Slot(
                                p + "conv_state",
                                TensorType.of(FloatType.F32, c.ssmConvKernel() - 1, convChannels)));
                s.add(
                        new Slot(
                                p + "recurrent_state",
                                TensorType.of(
                                        FloatType.F32, c.ssmTimeStepRank(), headVDim, headVDim)));
            } else {
                attentionStateSlots(s, p, c.compressRatios()[l] > 0);
            }
        }
        if (mtpLayer >= 0) {
            attentionStateSlots(s, "blk." + mtpLayer + ".", options.mtp().indexed());
            s.add(new Slot(MTP_HIDDEN, TensorType.of(FloatType.F32, 1, wide)));
        }
        if (ple != null) {
            if (ple.historyRows() > 0) {
                s.add(new Slot(PLE_HISTORY, TensorType.of(FloatType.F32, ple.historyRows(), wide)));
            }
            s.add(new Slot(PLE_WINDOW, TensorType.of(IntegerType.I32, ple.window())));
        }
        if (options.media()) {
            s.add(
                    new Slot(
                            CELL_POSITION,
                            TensorType.of(
                                    IntegerType.I32, options.contextCapacity(), MEDIA_COORDS)));
            s.add(new Slot(ROPE_DELTA, TensorType.of(IntegerType.I32, 1)));
        }
        return s;
    }

    private void attentionStateSlots(List<Slot> s, String p, boolean indexed) {
        TensorType cache = TensorType.of(FloatType.F16, options.contextCapacity(), kvDim);
        s.add(new Slot(p + "key_cache", cache));
        s.add(new Slot(p + "value_cache", cache));
        if (indexed) {
            s.add(
                    new Slot(
                            p + "index_cache",
                            TensorType.of(
                                    FloatType.F16,
                                    options.contextCapacity(),
                                    2L * c.indexerKeyLength())));
        }
    }

    /** {@link #checkpoints(Qwen4Exp.Configuration, Mtp)} without a draft block. */
    public static KvCheckpoints checkpoints(Qwen4Exp.Configuration c) {
        return checkpoints(c, null, false);
    }

    /** {@link #checkpoints(Qwen4Exp.Configuration, Mtp, boolean)} without media rows. */
    public static KvCheckpoints checkpoints(Qwen4Exp.Configuration c, Mtp mtp) {
        return checkpoints(c, mtp, false);
    }

    /**
     * The checkpoint layout of a program of {@code c}, in the byte order of jinfer's {@code
     * Qwen4ExpCheckpointCodec}: per position the K and V rows of every full-attention layer and the
     * indexer row (raw key | pooled key) of every QSA layer, the draft block's last ({@code mtp}
     * non-null), then the cell positions (each cell at its cache position, text only); at the
     * endpoint each recurrent layer's delta then conv state, the PLE history, the draft block's
     * pending row, the n-gram window, and the M-RoPE delta. Without {@code media} the program keeps
     * neither the cell positions nor the delta: they are checked to be the text ones on restore.
     */
    public static KvCheckpoints checkpoints(Qwen4Exp.Configuration c, Mtp mtp, boolean media) {
        List<Part> parts = new ArrayList<>();
        for (int l = 0; l < c.numberOfLayers(); l++) {
            if (c.isRecurrent()[l]) {
                continue;
            }
            parts.add(new Part.Rows("blk." + l + ".key_cache"));
            parts.add(new Part.Rows("blk." + l + ".value_cache"));
            if (c.compressRatios()[l] > 0) {
                parts.add(new Part.Rows("blk." + l + ".index_cache"));
            }
        }
        if (mtp != null) {
            String p = "blk." + c.numberOfLayers() + ".";
            parts.add(new Part.Rows(p + "key_cache"));
            parts.add(new Part.Rows(p + "value_cache"));
            if (mtp.indexed()) {
                parts.add(new Part.Rows(p + "index_cache"));
            }
        }
        parts.add(
                media
                        ? new Part.Rows(CELL_POSITION)
                        : new Part.Positions(
                                3, "media positions (cells off their cache position)"));
        for (int l = 0; l < c.numberOfLayers(); l++) {
            if (c.isRecurrent()[l]) {
                parts.add(new Part.Whole("blk." + l + ".recurrent_state"));
                parts.add(new Part.Whole("blk." + l + ".conv_state"));
            }
        }
        if (c.pleLayer() >= 0) {
            if (c.pleConvKernel() > 1) {
                parts.add(new Part.Whole(PLE_HISTORY));
            }
        }
        if (mtp != null) {
            parts.add(new Part.Whole(MTP_HIDDEN));
        }
        if (c.pleLayer() >= 0) {
            parts.add(new Part.Whole(PLE_WINDOW));
        }
        parts.add(
                media
                        ? new Part.Whole(ROPE_DELTA)
                        : new Part.Zeros(Integer.BYTES, true, "an M-RoPE delta (media positions)"));
        return KvCheckpoints.of(parts);
    }

    // ------------------------------------------------------------ forward

    private Value body(LlmProgram.Entry e) {
        HloBuilder b = e.b();
        WeightValues wv = e.weights();
        Map<String, Value> state = e.state();
        Value tokens = e.tokens(), pos = e.pos(), count = e.count();
        int rows = e.rows();

        Value x, mtpEmbedding = null, coords = null, pleTokens = tokens;
        Value[] cs;
        if (e.embedding()) {
            // Qwen4Exp.forwardMedia: rows as given, at (pos + delta + coordinate) per section
            x = e.embeddings();
            Value delta = state.get(ROPE_DELTA);
            Value base = b.add(pos, b.reshape(delta));
            coords = b.add(e.coords(), b.broadcastInDim(base, new long[0], rows, MEDIA_COORDS));
            cs = mropeCosSin(b, coords);
            state.put(ROPE_DELTA, b.add(delta, b.reshape(b.sub(e.advance(), count), 1)));
            // a media row hashes as the image token (Configuration.pleEmbeddingToken), and enters
            // the draft block as it came
            pleTokens =
                    b.constantI32(
                            filledInt(
                                    rows,
                                    c.pleImageToken() != 0 ? c.pleImageToken() : c.pleEosToken()),
                            rows);
            mtpEmbedding = x;
        } else {
            x = wv.rows("token_embd.weight", tokens);
            Value positions = e.positions();
            if (options.media()) {
                positions =
                        b.add(
                                positions,
                                b.broadcastInDim(
                                        b.reshape(state.get(ROPE_DELTA)), new long[0], rows));
                coords = b.broadcastInDim(positions, new long[] {0}, rows, MEDIA_COORDS);
            }
            cs = Rope.cosSin(b, positions, ropeTables());
            if (mtpLayer >= 0) {
                mtpEmbedding = wv.rows(MTP_TOKEN_EMBD, tokens);
            }
        }
        if (options.media()) {
            state.put(CELL_POSITION, writeRows(b, state.get(CELL_POSITION), coords, pos, count));
        }
        Value r = HyperConnections.widen(b, x, hc);
        Value pleEmbeddings = null;
        if (ple != null) {
            Value[] hashed = Ple.rows(b, ple, pleTokens, state.get(PLE_WINDOW), pos, count);
            state.put(PLE_WINDOW, hashed[1]);
            pleEmbeddings = Ple.embeddings(b, wv, ple, hashed[0], pleScaled);
        }
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (l == c.pleLayer()) {
                Value[] injected =
                        Ple.inject(b, wv, p, ple, r, pleEmbeddings, state.get(PLE_HISTORY), count);
                r = injected[0];
                if (injected[1] != null) {
                    state.put(PLE_HISTORY, injected[1]);
                }
            }
            r = block(b, wv, state, l, c.isRecurrent()[l], r, cs, pos, count, rows);
        }
        if (mtpLayer >= 0) {
            // Qwen4Exp.synchronizeMtp: row t pairs token t with the trunk's residual of row t − 1
            Value pending = state.get(MTP_HIDDEN);
            Value previous =
                    rows == 1 ? pending : b.concatenate(0, pending, b.sliceAxis(r, 0, 0, rows - 1));
            Value in = mtpInput(b, wv, mtpEmbedding, previous, rows);
            block(b, wv, state, mtpLayer, false, in, cs, pos, count, rows);
            state.put(MTP_HIDDEN, e.lastRealRow(r));
        }
        // the head mixer is the output norm (Qwen4Exp.logits)
        HyperConnections.Mix head =
                HyperConnections.mix(b, wv, "output_hc", Layout.HEAD, e.lastRow(r), hc);
        return wv.linear("output.weight", head.mixed());
    }

    /**
     * One block on the wide residual {@code r}: mix, attention or delta, combine, mix, MoE,
     * combine.
     */
    private Value block(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            int l,
            boolean recurrent,
            Value r,
            Value[] cs,
            Value pos,
            Value count,
            int rows) {
        String p = "blk." + l + ".";
        HyperConnections.Mix m =
                HyperConnections.mix(b, wv, p + "hc_attn", mixerLayout(p + "hc_attn"), r, hc);
        Value branch =
                recurrent
                        ? delta(b, wv, state, p, m.mixed(), count)
                        : attention(b, wv, state, p, m.mixed(), cs, pos, count, rows);
        r = HyperConnections.combine(b, r, branch, m.inject(), hc);
        m = HyperConnections.mix(b, wv, p + "hc_ffn", mixerLayout(p + "hc_ffn"), r, hc);
        return HyperConnections.combine(b, r, moe(b, wv, p, m.mixed()), m.inject(), hc);
    }

    /**
     * {@code Qwen4Exp.mtpInput}: per stream {@code k}, {@code eh_proj · [enorm(embedding);
     * hnorm_k(hidden_k)]}; {@code embedding} {@code [T, dim]}, {@code hidden} {@code [T, wide]}.
     */
    private Value mtpInput(HloBuilder b, WeightValues wv, Value embedding, Value hidden, int rows) {
        String p = "blk." + mtpLayer + ".nextn.";
        int k = c.hcCount();
        Value e = Norm.rms(b, embedding, wv.get(p + "enorm.weight"), c.rmsNormEps());
        Value h = HyperConnections.groupedNorm(b, hidden, wv.get(p + "hnorm.weight"), hc);
        Value pairs =
                b.concatenate(
                        2,
                        b.broadcastInDim(e, new long[] {0, 2}, rows, k, dim),
                        b.reshape(h, rows, k, dim));
        Value y = wv.linear(p + "eh_proj.weight", b.reshape(pairs, (long) rows * k, 2L * dim));
        return b.reshape(y, rows, wide);
    }

    /**
     * {@code Qwen4Exp.draft}: {@code depth} greedy steps of the draft block from the pending row
     * and the seed token, each at the next position (its cache rows written there), the next token
     * off the block's own head.
     */
    private Value draft(LlmProgram.Entry e, int depth) {
        HloBuilder b = e.b();
        WeightValues wv = e.weights();
        Map<String, Value> state = e.state();
        String p = "blk." + mtpLayer + ".nextn.";
        Value hidden = state.get(MTP_HIDDEN);
        Value token = e.tokens();
        Value[] drafted = new Value[depth];
        for (int i = 0; i < depth; i++) {
            Value pos = i == 0 ? e.pos() : b.addScalar(e.pos(), i);
            Value at = b.reshape(pos, 1);
            if (options.media()) { // Qwen4Exp.draftStep: the cell at (cell + delta) on every axis
                at = b.add(at, state.get(ROPE_DELTA));
                Value cell = b.broadcastInDim(at, new long[] {0}, 1, MEDIA_COORDS);
                state.put(CELL_POSITION, writeRows(b, state.get(CELL_POSITION), cell, pos, null));
            }
            Value[] cs = Rope.cosSin(b, at, ropeTables());
            Value in = mtpInput(b, wv, wv.rows(MTP_TOKEN_EMBD, token), hidden, 1);
            hidden = block(b, wv, state, mtpLayer, false, in, cs, pos, null, 1);
            HyperConnections.Mix head =
                    HyperConnections.mix(b, wv, p + "hc_head", Layout.HEAD, hidden, hc);
            token = argmax(b, wv.linear(MTP_OUTPUT, head.mixed()));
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

    /**
     * cos / sin {@code [Ctx/pool, lanes]} of every pool's first cell, at its 3D position ({@code
     * Qwen4Exp.indexerKeys}).
     */
    private Value[] pooledCosSin(HloBuilder b, Map<String, Value> state) {
        int pool = c.poolSize();
        long pools = options.contextCapacity() / pool;
        Value cells = b.sliceAxis(state.get(CELL_POSITION), 0, 0, pools * pool);
        Value first =
                b.reshape(
                        b.sliceAxis(b.reshape(cells, pools, pool, MEDIA_COORDS), 1, 0, 1),
                        pools,
                        MEDIA_COORDS);
        return mropeCosSin(b, first);
    }

    /**
     * {@code rows} ({@code [T, k]}) written into {@code table} ({@code [Ctx, k]}) at {@code pos};
     * with {@code count}, only the first {@code count} rows (the others keep the table's).
     */
    private static Value writeRows(HloBuilder b, Value table, Value rows, Value pos, Value count) {
        long[] d = HloBuilder.dims(rows);
        List<Value> at = List.of(pos, b.scalar(IntegerType.I32, 0));
        if (count != null) {
            Value old = b.dynamicSlice(table, at, d[0], d[1]);
            Value row = b.iota(IntegerType.I32, 0, d[0], d[1]);
            rows =
                    b.select(
                            b.compare(
                                    HloBuilder.Cmp.LT,
                                    row,
                                    b.broadcastInDim(count, new long[0], d[0], d[1])),
                            rows,
                            old);
        }
        return b.dynamicUpdateSlice(table, rows, at);
    }

    /**
     * cos / sin {@code [T, lanes]} for absolute M-RoPE coordinates {@code [T, 3]}: lane {@code j}
     * reads the coordinate of its section, as {@code Qwen4Exp.fillRope} (interleaved sections:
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

    private static int[] filledInt(int n, int value) {
        int[] a = new int[n];
        java.util.Arrays.fill(a, value);
        return a;
    }

    private Rope.Tables ropeTables() {
        int ropeDim = c.ropeDimensionCount();
        return Rope.Tables.of(RoPE.plain(ropeDim, c.ropeTheta()), ropeDim / 2);
    }

    private Value moe(HloBuilder b, WeightValues wv, String p, Value h) {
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
        // The shared expert's projections go through WeightValues.linear: tiled at decode, and
        // never `x · Wᵀ` on a whole decoded weight, which XLA CPU transposes on every call.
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
        Value packed = b.reshape(wv.linear(p + "attn_q.weight", h), rows, heads, 2, hd);
        Value q = b.reshape(b.sliceAxis(packed, 2, 0, 1), rows, heads, hd);
        Value gate = b.reshape(b.sliceAxis(packed, 2, 1, 2), rows, qDim);
        Value k = b.reshape(wv.linear(p + "attn_k.weight", h), rows, kvHeads, hd);
        Value v = wv.linear(p + "attn_v.weight", h);
        q = Rope.neox(b, Norm.rms(b, q, wv.get(p + "attn_q_norm.weight"), eps), cs[0], cs[1]);
        k = Rope.neox(b, Norm.rms(b, k, wv.get(p + "attn_k_norm.weight"), eps), cs[0], cs[1]);
        Value cells = null;
        if (state.containsKey(p + "index_cache")) {
            Value[] indexed =
                    Qsa.keys(
                            b,
                            wv,
                            p,
                            qsa,
                            h,
                            state.get(p + "index_cache"),
                            pos,
                            count,
                            ropeTables(),
                            state.containsKey(CELL_POSITION) ? pooledCosSin(b, state) : null);
            state.put(p + "index_cache", indexed[0]);
            if (selects) {
                cells =
                        Qsa.cells(
                                b,
                                wv,
                                p,
                                qsa,
                                h,
                                indexed[1],
                                cs[0],
                                cs[1],
                                pos,
                                options.contextCapacity());
            }
        }
        Attention.Result r =
                Attention.gqa(
                        b,
                        Attention.Spec.causal(heads, kvHeads, hd),
                        b.reshape(q, rows, qDim),
                        b.reshape(k, rows, kvDim),
                        v,
                        state.get(p + "key_cache"),
                        state.get(p + "value_cache"),
                        pos,
                        count,
                        null,
                        null,
                        cells);
        state.put(p + "key_cache", r.keyCache());
        state.put(p + "value_cache", r.valueCache());
        Value gated = b.mul(r.output(), b.logistic(gate));
        return wv.linear(p + "attn_output.weight", gated);
    }

    private Value delta(
            HloBuilder b,
            WeightValues wv,
            Map<String, Value> state,
            String p,
            Value h,
            Value count) {
        int hs = c.ssmTimeStepRank(), inner = c.ssmInnerSize();
        DeltaNet.Spec s =
                new DeltaNet.Spec(
                        c.ssmGroupCount(), hs, headVDim, c.ssmConvKernel(), c.rmsNormEps());
        Value qkv, z, beta, alpha;
        if (merged(p, "attn_qkv_gate")) {
            Value both = wv.linear(p + "attn_qkv_gate.weight", h);
            qkv = b.sliceAxis(both, 1, 0, convChannels);
            z = b.sliceAxis(both, 1, convChannels, convChannels + inner);
        } else {
            qkv = wv.linear(p + "attn_qkv.weight", h);
            z = wv.linear(p + "attn_gate.weight", h);
        }
        if (merged(p, "ssm_beta_alpha")) {
            Value both = wv.linear(p + "ssm_beta_alpha.weight", h);
            beta = b.sliceAxis(both, 1, 0, hs);
            alpha = b.sliceAxis(both, 1, hs, 2L * hs);
        } else {
            beta = wv.linear(p + "ssm_beta.weight", h);
            alpha = wv.linear(p + "ssm_alpha.weight", h);
        }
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
                        c.rmsNormEps(),
                        DeltaNet.Gate.SIGMOID);
        return wv.linear(p + "ssm_out.weight", out);
    }
}
