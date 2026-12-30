package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.models.bailingmoe3.BailingMoe3;
import com.qxotic.jinfer.models.gemma4.Gemma4;
import com.qxotic.jinfer.models.gptoss.GptOss;
import com.qxotic.jinfer.models.laguna.Laguna;
import com.qxotic.jinfer.models.lfm2.Lfm2;
import com.qxotic.jinfer.models.lfm3.Lfm3;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.models.maple.Maple;
import com.qxotic.jinfer.models.mellum.Mellum;
import com.qxotic.jinfer.models.nemotronh.NemotronH;
import com.qxotic.jinfer.models.qwen3.Qwen3;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jinfer.models.qwen4exp.Qwen4Exp;
import com.qxotic.jinfer.stablehlo.models.bailingmoe3.BailingMoe3HloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4HloExporter;
import com.qxotic.jinfer.stablehlo.models.gptoss.GptOssHloExporter;
import com.qxotic.jinfer.stablehlo.models.laguna.LagunaHloExporter;
import com.qxotic.jinfer.stablehlo.models.lfm2.Lfm2HloExporter;
import com.qxotic.jinfer.stablehlo.models.lfm3.Lfm3HloExporter;
import com.qxotic.jinfer.stablehlo.models.llama.LlamaHloExporter;
import com.qxotic.jinfer.stablehlo.models.maple.MapleHloExporter;
import com.qxotic.jinfer.stablehlo.models.mellum.MellumHloExporter;
import com.qxotic.jinfer.stablehlo.models.nemotronh.NemotronHHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen3.Qwen3HloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.PrismRotation;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloCheckpoints;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.nn.Linear;
import com.qxotic.jinfer.stablehlo.nn.Qsa;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import java.lang.foreign.MemorySegment;
import java.util.EnumSet;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/**
 * Exports a loaded jinfer language model with its exporter: the dispatch from a Java model class to
 * its {@code <Arch>HloExporter} and the options its checkpoint needs (RoPE schedule, biases, Prism
 * rotation, LFM2 / LFM3 / Gemma 4 optional tensors), so a caller holding any supported model gets
 * its program in one call.
 */
public final class HloExports {

    private HloExports() {}

    /** The {@code general.architecture} values whose Java model {@link #export} handles. */
    public static final Set<String> ARCHITECTURES =
            Set.of(
                    "qwen35",
                    "qwen35moe",
                    "qwen3",
                    "llama",
                    "minicpm",
                    "mistral3",
                    "smollm3",
                    "mellum",
                    "maple",
                    "laguna",
                    "gpt-oss",
                    "lfm2",
                    "lfm2moe",
                    "lfm3",
                    "nemotron_h",
                    "nemotron_h_moe",
                    "bailingmoe3",
                    "gemma4",
                    "qwen4exp");

    /** The fallbacks a raw export reads formats through: the tied heads, sidecar's included. */
    private static final Map<String, String> FORMAT_FALLBACKS =
            Map.of(
                    "output.weight",
                    "token_embd.weight",
                    Qwen4ExpHloExporter.MTP_OUTPUT,
                    Qwen4ExpHloExporter.MTP_TOKEN_EMBD);

    /** The GGUF block formats {@link WeightMode#RAW} keeps as blocks. */
    public static final Set<Quant.Format> BLOCK_FORMATS =
            java.util.Collections.unmodifiableSet(
                    EnumSet.complementOf(
                            EnumSet.of(Quant.Format.F32, Quant.Format.F16, Quant.Format.BF16)));

    /** How weights are stored in the program (plan §2.3). */
    public enum WeightMode {
        /** Dequantized to f32 on the host. */
        F32,
        /** Dequantized on the host, stored as bf16. */
        BF16,
        /**
         * Matrices in a block format the program decodes ({@link #BLOCK_FORMATS}: Q8_0, Q4_0, Q4_1,
         * Q5_0, Q5_1, MXFP4, NVFP4, Q4_K, Q5_K, Q6_K) kept as GGUF blocks; others f32.
         */
        RAW,
        /**
         * {@link #RAW}, the program shaped for a backend that fuses a decode into its contraction
         * (IREE, with the mmt4d ukernels off): Q4_K projections of a few rows contracted by nibble
         * plane, untiled ({@code WeightValues#FUSED_DECODE}). XLA runs it too, slower.
         */
        RAW_FUSED;

        public static WeightMode parse(String s) {
            return valueOf(s.trim().toUpperCase(java.util.Locale.ROOT));
        }
    }

    /**
     * Static shapes of the program: {@code contextCapacity} positions, one entry per {@code
     * rowCounts} value ({@code 1} = decode, {@code T > 1} = padded prefill bucket); {@code
     * draftDepth > 0}: for a checkpoint with a draft head (Qwen3.5's MTP layer), a {@code
     * draft_<draftDepth>} entry and a {@code score_<draftDepth + 1>} entry, for speculative
     * decoding ({@link HloLanguageModel#speculate}); 0: none, the draft head is not exported.
     * {@code mediaRows}: for a model that reads media rows in the program (Qwen3.5, Qwen4, Gemma 4,
     * LFM2, LFM3), one padded {@code embed_N} entry per value, so {@link HloLanguageModel#ingest}
     * takes {@code Batch.Input.Embeddings}; empty: none (other models ignore it).
     */
    public record Settings(
            int contextCapacity,
            int[] rowCounts,
            WeightMode weights,
            int draftDepth,
            int[] mediaRows) {
        public Settings {
            if (contextCapacity <= 0) {
                throw new IllegalArgumentException("contextCapacity " + contextCapacity);
            }
            if (rowCounts.length == 0) {
                throw new IllegalArgumentException("no entry");
            }
            if (draftDepth < 0 || draftDepth > 8) {
                throw new IllegalArgumentException("draftDepth " + draftDepth + " outside 0..8");
            }
            rowCounts = rowCounts.clone();
            mediaRows = mediaRows.clone();
            for (int n : mediaRows) {
                if (n < 1) {
                    throw new IllegalArgumentException("media rows " + n);
                }
            }
        }

        /** Without media entries. */
        public Settings(int contextCapacity, int[] rowCounts, WeightMode weights, int draftDepth) {
            this(contextCapacity, rowCounts, weights, draftDepth, new int[0]);
        }

        /** Without draft or media entries. */
        public Settings(int contextCapacity, int[] rowCounts, WeightMode weights) {
            this(contextCapacity, rowCounts, weights, 0);
        }
    }

    /**
     * The program of {@code model} (a Java model loaded from {@code gguf}, whose tensors are {@code
     * tensors}).
     *
     * @throws UnsupportedOperationException for a model class without exporter
     */
    public static ExportedModel export(
            LanguageModel<?, ?, ?> model,
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            Settings s) {
        // JINFER_NO_SCALE_BARRIERS=1: no per-block optimization_barrier (IREE keeps the tile loops
        // on the device, see Quant#SCALE_BARRIERS); XLA exports keep them. Qwen4-35B on IREE with
        // RAW: decode -16 %, prefill_32 time and peak memory unchanged (the frontier gates bound
        // it), so set it for a RAW package that only IREE runs. No gain with RAW_FUSED, which has
        // few tile loops left and whose planes keep their barrier (Quant#planes).
        boolean barriers = !"1".equals(System.getenv("JINFER_NO_SCALE_BARRIERS"));
        ScopedValue.Carrier c = ScopedValue.where(Quant.SCALE_BARRIERS, barriers);
        // no concatenate in the K-quant decoders only in a package that IREE runs: XLA CPU decodes
        // much slower without (Quant#CONCAT_FREE)
        c = c.where(Quant.CONCAT_FREE, !barriers || s.weights() == WeightMode.RAW_FUSED);
        // JINFER_BLOCKED_TILES=1: long tile loops as two nested ones, for a RAW package that only
        // IREE runs (it copies the loop's output every iteration, see Linear#BLOCKED_TILES):
        // Qwen4-35B decode -19 to -30 % on top of JINFER_NO_SCALE_BARRIERS=1, same logits
        if ("1".equals(System.getenv("JINFER_BLOCKED_TILES"))) {
            c = c.where(Linear.BLOCKED_TILES, true);
        }
        // JINFER_QSA_STABLE_TIES=1: Qsa.select as a stable top-k (no tie replay loop)
        if ("1".equals(System.getenv("JINFER_QSA_STABLE_TIES"))) {
            c = c.where(Qsa.TIE_REPLAY, false);
        }
        if (s.weights() == WeightMode.RAW_FUSED) {
            c = c.where(WeightValues.FUSED_DECODE, true);
        }
        return c.call(() -> exportModel(model, gguf, tensors, s));
    }

    private static ExportedModel exportModel(
            LanguageModel<?, ?, ?> model,
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            Settings s) {
        ElementType type = s.weights() == WeightMode.BF16 ? FloatType.BF16 : FloatType.F32;
        Map<String, Quant.Format> formats =
                s.weights() == WeightMode.RAW || s.weights() == WeightMode.RAW_FUSED
                        ? GgufWeights.formats(tensors, FORMAT_FALLBACKS, BLOCK_FORMATS)
                        : Map.of();
        int ctx = s.contextCapacity();
        int[] rows = s.rowCounts();
        return switch (model) {
            case Qwen35 m -> {
                Qwen35HloExporter.Options o =
                        new Qwen35HloExporter.Options(ctx, rows)
                                .withWeightType(type)
                                .withFormats(formats)
                                .withRotation(
                                        PrismRotation.read(
                                                gguf, m.configuration(), tensors.keySet()));
                int d = s.draftDepth();
                if (d > 0 && m.configuration().nextnPredictLayers() == 1) {
                    o =
                            o.withMtp(
                                            Qwen35HloExporter.Mtp.of(
                                                    m.configuration(), tensors.keySet()),
                                            d)
                                    .withScoreRows(d + 1);
                }
                if (s.mediaRows().length > 0) {
                    o = o.withMedia(s.mediaRows());
                }
                yield Qwen35HloExporter.export(m.configuration(), o);
            }
            case Qwen3 m ->
                    Qwen3HloExporter.export(
                            m.configuration(),
                            new Qwen3HloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats)
                                    .withRope(m.weights().rope()));
            case Llama m ->
                    LlamaHloExporter.export(
                            m.configuration(),
                            new LlamaHloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats)
                                    .withRope(m.weights().rope())
                                    .withBiases(LlamaHloExporter.biasesOf(tensors.keySet())));
            case Mellum m ->
                    MellumHloExporter.export(
                            m.configuration(),
                            new MellumHloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats));
            case Maple m ->
                    MapleHloExporter.export(
                            m.configuration(),
                            new MapleHloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats));
            case Laguna m ->
                    LagunaHloExporter.export(
                            m.configuration(),
                            new LagunaHloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats));
            case GptOss m ->
                    GptOssHloExporter.export(
                            m.configuration(),
                            new GptOssHloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats));
            case Lfm2 m ->
                    Lfm2HloExporter.export(
                            m.configuration(),
                            new Lfm2HloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats)
                                    .withTensors(tensors.keySet())
                                    .withMedia(s.mediaRows()));
            case Lfm3 m ->
                    Lfm3HloExporter.export(
                            m.configuration(),
                            new Lfm3HloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats)
                                    .withRope(m.weights().ropeFull(), m.weights().ropeSwa())
                                    .withTensors(tensors.keySet())
                                    .withMedia(s.mediaRows()));
            case NemotronH m ->
                    NemotronHHloExporter.export(
                            m.configuration(),
                            new NemotronHHloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats)
                                    .withTensors(tensors.keySet()));
            case BailingMoe3 m ->
                    BailingMoe3HloExporter.export(
                            m.configuration(),
                            new BailingMoe3HloExporter.Options(ctx, rows)
                                    .withWeightType(type)
                                    .withFormats(formats)
                                    .withRope(m.weights().rope()));
            case Gemma4 m -> {
                Gemma4HloExporter.Options o =
                        new Gemma4HloExporter.Options(ctx, rows)
                                .withWeightType(type)
                                .withFormats(formats)
                                .withRope(m.weights().ropeFull())
                                .withTensors(tensors.keySet());
                if (s.mediaRows().length > 0) {
                    // Gemma4.forward on embeddings: per-layer inputs of <pad>, else token 0
                    int pad =
                            m.tokenizer() == null
                                    ? 0
                                    : m.tokenizer().vocabulary().findId("<pad>").orElse(0);
                    o = o.withMedia(pad, s.mediaRows());
                }
                yield Gemma4HloExporter.export(m.configuration(), o);
            }
            case Qwen4Exp m -> {
                Qwen4ExpHloExporter.Options o =
                        new Qwen4ExpHloExporter.Options(ctx, rows)
                                .withWeightType(type)
                                .withFormats(formats)
                                .withTensors(tensors.keySet());
                MemoryView<MemorySegment> ple = tensors.get("per_layer_token_embd.weight");
                if (ple != null) {
                    // a padded table keeps its stored rows (the head ranges index a prefix)
                    o = o.withPleRows(ple.dataType().logicalShape(ple.shape()).flatAt(0));
                }
                int d = s.draftDepth();
                // the draft block: the mtp-*.gguf sidecar attached, its tensors merged
                // (withSidecar)
                if (d > 0
                        && m.speculationReady()
                        && tensors.containsKey(Qwen4ExpHloExporter.MTP_TOKEN_EMBD)) {
                    String index =
                            "blk." + m.configuration().numberOfLayers() + ".indexer.k_proj.weight";
                    o =
                            o.withMtp(new Qwen4ExpHloExporter.Mtp(tensors.containsKey(index)), d)
                                    .withScoreRows(d + 1);
                }
                if (s.mediaRows().length > 0) {
                    o = o.withMedia(s.mediaRows());
                }
                yield Qwen4ExpHloExporter.export(m.configuration(), o);
            }
            default ->
                    throw new UnsupportedOperationException(
                            "no StableHLO exporter for " + model.getClass().getName());
        };
    }

    /**
     * The checkpoint layout of {@code model}'s program, the one of its own {@code CheckpointCodec}
     * (each exporter's parity test moves checkpoints both ways), or empty when the program does not
     * hold the whole state the codec carries (BailingMoE3 with a NextN layer) or the model has no
     * codec.
     */
    public static Optional<KvCheckpoints> checkpoints(LanguageModel<?, ?, ?> model) {
        return checkpoints(model, null);
    }

    /**
     * {@link #checkpoints(LanguageModel)} for {@code exported}, {@code model}'s program as {@link
     * #export} made it (null: the default settings'): its state slots tell which optional parts it
     * holds (Qwen3.5's MTP layer, its M-RoPE delta).
     */
    public static Optional<KvCheckpoints> checkpoints(
            LanguageModel<?, ?, ?> model, ExportedModel exported) {
        if (model.checkpointCodec().isEmpty()) {
            return Optional.empty();
        }
        KvCheckpoints c =
                switch (model) {
                    case Qwen35 m ->
                            new Qwen35HloCheckpoints(
                                            m.configuration(),
                                            hasState(exported, Qwen35HloExporter.MTP_HIDDEN),
                                            hasState(exported, Qwen35HloExporter.ROPE_DELTA))
                                    .layout();
                    case Qwen3 m -> KvCheckpoints.ofLayers(m.configuration().numberOfLayers());
                    case Llama m -> KvCheckpoints.ofLayers(m.configuration().numberOfLayers());
                    case Mellum m -> KvCheckpoints.ofLayers(m.configuration().numberOfLayers());
                    case Maple m -> KvCheckpoints.ofLayers(m.configuration().numberOfLayers());
                    case Laguna m -> KvCheckpoints.ofLayers(m.configuration().numberOfLayers());
                    case GptOss m -> KvCheckpoints.ofLayers(m.configuration().numberOfLayers());
                    case Lfm2 m -> Lfm2HloExporter.checkpoints(m.configuration());
                    case Lfm3 m -> Lfm3HloExporter.checkpoints(m.configuration());
                    case NemotronH m -> NemotronHHloExporter.checkpoints(m.configuration());
                    case BailingMoe3 m ->
                            m.configuration().nextnPredictLayers() != 0
                                    ? null
                                    : BailingMoe3HloExporter.checkpoints(m.configuration());
                    case Gemma4 m -> Gemma4HloExporter.checkpoints(m.configuration());
                    case Qwen4Exp m ->
                            Qwen4ExpHloExporter.checkpoints(
                                    m.configuration(),
                                    !hasState(exported, Qwen4ExpHloExporter.MTP_HIDDEN)
                                            ? null
                                            : new Qwen4ExpHloExporter.Mtp(
                                                    hasState(
                                                            exported,
                                                            "blk."
                                                                    + m.configuration()
                                                                            .numberOfLayers()
                                                                    + ".index_cache")),
                                    hasState(exported, Qwen4ExpHloExporter.ROPE_DELTA));
                    default -> null;
                };
        return Optional.ofNullable(c);
    }

    /**
     * The weight fallbacks of {@code exported}'s package: the tied output head, and the tied head
     * of a draft sidecar ({@code mtp:output.weight}) when the program takes one.
     */
    public static Map<String, String> weightFallbacks(ExportedModel exported) {
        boolean sidecar =
                exported.manifest().weights().stream()
                        .anyMatch(w -> w.name().equals(Qwen4ExpHloExporter.MTP_OUTPUT));
        if (!sidecar) {
            return GgufWeights.TIED_OUTPUT;
        }
        Map<String, String> m = new java.util.HashMap<>(GgufWeights.TIED_OUTPUT);
        m.putAll(Qwen4ExpHloExporter.WEIGHT_FALLBACKS);
        return Map.copyOf(m);
    }

    /**
     * {@code tensors} (the model's GGUF) with the tensors of its draft sidecar ({@code mtp-*.gguf},
     * {@code sidecar}) under their slot names, for an architecture whose sidecar names collide with
     * the model's (Qwen4: {@code token_embd} / {@code output} become {@code mtp:…}); {@code
     * sidecar} null or empty: {@code tensors}.
     */
    public static Map<String, MemoryView<MemorySegment>> withSidecar(
            String architecture,
            Map<String, MemoryView<MemorySegment>> tensors,
            Map<String, MemoryView<MemorySegment>> sidecar) {
        if (sidecar == null || sidecar.isEmpty()) {
            return tensors;
        }
        if (!architecture.equals("qwen4exp")) {
            throw new UnsupportedOperationException(
                    "'" + architecture + "' takes no draft sidecar on StableHLO");
        }
        Map<String, MemoryView<MemorySegment>> out = new java.util.HashMap<>(tensors);
        Qwen4ExpHloExporter.sidecarTensors(sidecar)
                .forEach(
                        (name, v) -> {
                            if (out.putIfAbsent(name, v) != null) {
                                throw new IllegalArgumentException(
                                        "the draft sidecar's " + name + " is also the model's");
                            }
                        });
        return out;
    }

    private static boolean hasState(ExportedModel exported, String slot) {
        return exported != null
                && exported.manifest().state().stream().anyMatch(x -> x.name().equals(slot));
    }
}
