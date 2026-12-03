package com.qxotic.jinfer.models.laguna;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.stablehlo.models.laguna.LagunaHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Laguna export ({@link LagunaHloExporter}) against the Java {@code Laguna}: per-layer query head
 * counts (4, 2, 6, 4), a dense leading layer then MoE layers (sigmoid router with a selection bias,
 * weights scaled, ungated shared expert), window layers (window 4, plain RoPE on 4 lanes, own
 * theta) and full layers (YaRN on 8 lanes), softplus per-head attention gates. Every call fits one
 * entry (the batch's own K/V are attended in f32).
 */
class LagunaHloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    static Laguna.Configuration config() {
        return new Laguna.Configuration(
                32, // embeddingLength
                4, // numberOfLayers
                new int[] {4, 2, 6, 4}, // query heads per layer
                2, // keyValueHeadCount
                8, // headSize
                32, // vocabularySize
                64, // maxContextLength
                1e-6f,
                64, // feedForwardLength (dense layers)
                1, // denseLeadingLayers
                4, // expertCount
                2, // expertUsedCount
                32, // expertFeedForwardLength
                32, // sharedFeedForwardLength
                2.5f, // expertWeightsScale
                4, // slidingWindow
                new boolean[] {false, true, true, false},
                8, // ropeDimensionCount (full layers)
                4, // ropeDimensionCountSwa
                10_000.0,
                5_000.0,
                4f, // YaRN factor
                16,
                32f,
                1f,
                1.2f);
    }

    @Test
    void interpreter() {
        check(false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(false, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(false, m -> new IreeHloRunner(m, config));
        check(true, m -> new IreeHloRunner(m, config));
    }

    @Test
    void checkpointsMoveBothWays() {
        Laguna.Configuration c = config();
        try (Arena arena = Arena.ofShared()) {
            ExportedModel exported =
                    LagunaHloExporter.export(c, new LagunaHloExporter.Options(CONTEXT, 8, 1));
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena);
            Laguna model = new Laguna(c, null, Laguna.loadWeights(ckpt.tensors(), c));
            LlmParity.checkpointsMoveBothWays(
                    "laguna",
                    model,
                    exported,
                    ckpt.tensors(),
                    c.numberOfLayers(),
                    new int[] {3, 1, 4, 1, 5, 9, 2},
                    new int[] {6, 5, 3, 5, 8},
                    5e-4);
        }
    }

    private static void check(boolean rawQ8Tied, Function<ExportedModel, HloRunner> open) {
        Laguna.Configuration c = config();
        LagunaHloExporter.Options options = new LagunaHloExporter.Options(CONTEXT, 8, 1);
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            LagunaHloExporter.export(c, options).manifest().weights(),
                            rawQ8Tied,
                            rawQ8Tied,
                            arena);
            ExportedModel exported =
                    LagunaHloExporter.export(c, options.withFormats(ckpt.formats()));
            Laguna model = new Laguna(c, null, Laguna.loadWeights(ckpt.tensors(), c));
            LlmParity.run(
                    "laguna" + (rawQ8Tied ? " (raw Q8_0, tied)" : ""),
                    model,
                    exported,
                    ckpt.tensors(),
                    open,
                    CALLS,
                    5e-4,
                    (state, runner) -> {
                        LlmParity.compareKvCaches(state.keyCache, state.valueCache, runner, false);
                    });
        }
    }
}
