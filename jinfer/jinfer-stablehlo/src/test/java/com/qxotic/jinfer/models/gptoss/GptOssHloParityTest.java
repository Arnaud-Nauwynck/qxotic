package com.qxotic.jinfer.models.gptoss;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.gptoss.GptOssHloExporter;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * gpt-oss export ({@link GptOssHloExporter}) against the Java {@code GptOss}: sliding layers
 * (window 4) and full layers, Q/K/V/output biases, YaRN RoPE, per-head attention sinks, router with
 * bias → top-2 of the raw logits → softmax × scale, experts with biases and the clamped SwiGLU; the
 * last layer is the lazy tail (cache only, output row only). Prompts long enough for the windows to
 * slide. Every call fits one entry (the batch's own K/V are attended in f32).
 */
class GptOssHloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    static GptOss.Configuration config() {
        return new GptOss.Configuration(
                32, // embeddingLength
                4, // numberOfLayers
                4, // heads
                2, // KV heads
                8, // headSize
                32, // vocabularySize
                64, // maxContextLength
                1e-5f,
                10_000.0,
                4f, // YaRN factor
                16, // original context
                4, // slidingWindow
                new boolean[] {true, false, true, false},
                4, // experts
                2, // used
                32, // expert FF
                1.5f); // expertWeightsScale
    }

    @Test
    void interpreter() {
        check(false, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void interpreterGatherAndDense() {
        check(false, Moe.Impl.GATHER, InterpreterHloRunner::new);
        check(false, Moe.Impl.DENSE, InterpreterHloRunner::new);
    }

    /** Linear caches on the sliding layers too: same logits, the full layers' caches compared. */
    @Test
    void interpreterLinearCaches() {
        check(false, Moe.Impl.AUTO, 1f, true, InterpreterHloRunner::new);
    }

    /** Expert gate / up weights × 12, so the SwiGLU clamp at ±7 bites on many lanes. */
    @Test
    void interpreterClampBites() {
        check(false, Moe.Impl.AUTO, 12f, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(true, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(false, Moe.Impl.AUTO, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(true, Moe.Impl.AUTO, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        checkMxfp4(m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(false, Moe.Impl.AUTO, m -> new IreeHloRunner(m, config));
        check(true, Moe.Impl.AUTO, m -> new IreeHloRunner(m, config));
        checkMxfp4(m -> new IreeHloRunner(m, config));
    }

    @Test
    void checkpointsMoveBothWays() {
        GptOss.Configuration c = config();
        try (Arena arena = Arena.ofShared()) {
            ExportedModel exported =
                    GptOssHloExporter.export(c, new GptOssHloExporter.Options(CONTEXT, 8, 1));
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena);
            GptOss model = new GptOss(c, null, GptOss.loadWeights(ckpt.tensors(), c));
            LlmParity.checkpointsMoveBothWays(
                    "gpt-oss",
                    model,
                    exported,
                    ckpt.tensors(),
                    c.numberOfLayers(),
                    new int[] {3, 1, 4, 1, 5, 9, 2},
                    new int[] {6, 5, 3, 5, 8},
                    5e-4);
        }
    }

    private static void check(
            boolean rawQ8Tied, Moe.Impl moe, Function<ExportedModel, HloRunner> open) {
        check(rawQ8Tied, moe, 1f, false, open);
    }

    /**
     * Real gpt-oss layout: MXFP4 experts, Q8_0 attention, tied Q8_0 embedding, all decoded in the
     * program (raw mode).
     */
    @Test
    void interpreterRawMxfp4Experts() {
        checkMxfp4(InterpreterHloRunner::new);
    }

    private static void checkMxfp4(Function<ExportedModel, HloRunner> open) {
        check(
                name ->
                        name.endsWith(".bias")
                                ? null
                                : name.contains("_exps.") ? Quant.Format.MXFP4 : Quant.Format.Q8_0,
                true,
                " (raw MXFP4 experts)",
                Moe.Impl.AUTO,
                1f,
                false,
                open);
    }

    private static void check(
            boolean rawQ8Tied,
            Moe.Impl moe,
            float expertScale,
            boolean linearCaches,
            Function<ExportedModel, HloRunner> open) {
        check(
                name -> rawQ8Tied && !name.endsWith(".bias") ? Quant.Format.Q8_0 : null,
                rawQ8Tied,
                rawQ8Tied ? " (raw Q8_0, tied)" : "",
                moe,
                expertScale,
                linearCaches,
                open);
    }

    private static void check(
            Function<String, Quant.Format> formats,
            boolean tied,
            String tag,
            Moe.Impl moe,
            float expertScale,
            boolean linearCaches,
            Function<ExportedModel, HloRunner> open) {
        GptOss.Configuration c = config();
        GptOssHloExporter.Options options =
                new GptOssHloExporter.Options(CONTEXT, 8, 1).withMoe(moe);
        if (linearCaches) {
            options = options.withLinearCaches();
        }
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            GptOssHloExporter.export(c, options).manifest().weights(),
                            formats, // biases: f32 in GptOss
                            tied,
                            arena);
            if (expertScale != 1f) {
                var memory = MemoryAllocators.ofArena(arena);
                for (int l = 0; l < c.numberOfLayers(); l++) {
                    for (String n : new String[] {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
                        String name = "blk." + l + "." + n;
                        MemoryView<MemorySegment> t = ckpt.tensors().get(name);
                        float[] v = Views.toFloatArray(t, name);
                        for (int i = 0; i < v.length; i++) {
                            v[i] *= expertScale;
                        }
                        ckpt.tensors().put(name, Views.fromFloatArray(memory, v).view(t.shape()));
                    }
                }
            }
            ExportedModel exported =
                    GptOssHloExporter.export(c, options.withFormats(ckpt.formats()));
            GptOss model = new GptOss(c, null, GptOss.loadWeights(ckpt.tensors(), c));
            LlmParity.run(
                    "gpt-oss "
                            + moe
                            + (expertScale != 1f ? " ×" + expertScale : "")
                            + (linearCaches ? " (linear caches)" : "")
                            + tag,
                    model,
                    exported,
                    ckpt.tensors(),
                    open,
                    CALLS,
                    5e-4,
                    (state, runner) ->
                            LlmParity.compareKvCaches(
                                    state.keyCache, state.valueCache, runner, linearCaches));
        }
    }
}
