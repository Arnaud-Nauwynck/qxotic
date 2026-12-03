package com.qxotic.jinfer.models.maple;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.stablehlo.models.maple.MapleHloExporter;
import com.qxotic.jinfer.stablehlo.nn.Quant;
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
 * Maple export ({@link MapleHloExporter}) against the Java {@code Maple}: sliding layers (window 4,
 * NeoX RoPE) and full layers (no RoPE), MoE with softmax-all → top-2 → {@code expertWeightsScale /
 * Σ}, experts with SwiGLU clamped per layer (a tight clamp so it bites); prompts long enough for
 * the windows to slide. Every call fits one entry (the batch's own K/V are attended in f32).
 */
class MapleHloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    /**
     * dim 32, 4 layers (sliding, full, sliding, full), 4 heads / 2 KV heads of 8, rope over 4 of
     * each head, 4 experts of 32, top 2.
     */
    static Maple.Configuration config(float weightsScale, float clamp) {
        return config(weightsScale, clamp, 32);
    }

    /** As above with experts of {@code expertFf}. */
    static Maple.Configuration config(float weightsScale, float clamp, int expertFf) {
        return config(32, weightsScale, clamp, expertFf);
    }

    /** As above with an embedding of {@code dim}. */
    static Maple.Configuration config(int dim, float weightsScale, float clamp, int expertFf) {
        return new Maple.Configuration(
                dim,
                4,
                4,
                2,
                8,
                4,
                32,
                64,
                1e-6f,
                10_000.0,
                4,
                new boolean[] {true, false, true, false},
                4,
                2,
                expertFf,
                weightsScale,
                new float[] {clamp, 0.4f, clamp, 7f});
    }

    @Test
    void interpreter() {
        check(config(2.5f, 0.3f), false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(config(1f, 0.3f), true, InterpreterHloRunner::new);
    }

    /**
     * One legacy / FP4 block format per matrix kind, all decoded in the program, the embedding
     * gathered from Q4_0 blocks (tied head). Every format must be used by some tensor.
     */
    @Test
    void interpreterRawLegacyFormats() {
        checkLegacy(InterpreterHloRunner::new);
    }

    private static void checkLegacy(Function<ExportedModel, HloRunner> open) {
        Function<String, Quant.Format> formats =
                name ->
                        name.endsWith("ffn_gate_inp.weight")
                                ? null // f32 in Maple
                                : name.startsWith("token_embd")
                                        ? Quant.Format.Q4_0
                                        : name.contains("attn_q.")
                                                ? Quant.Format.Q4_1
                                                : name.contains("attn_k.")
                                                        ? Quant.Format.Q5_0
                                                        : name.contains("attn_v.")
                                                                ? Quant.Format.Q5_1
                                                                : name.contains("attn_output")
                                                                        ? Quant.Format.MXFP4
                                                                        : Quant.Format.NVFP4;
        check(
                config(1f, 0.3f, 64), // NVFP4 needs an inner dim of 64: the experts' down
                formats,
                " (raw legacy formats, tied)",
                open);
    }

    /**
     * The low-bit formats (1–2 bit, ternary), one per matrix kind, the embedding gathered from
     * TQ1_0 blocks (tied head): an embedding of 256 so that the 128- and 256-element blocks fit.
     */
    @Test
    void interpreterRawLowBitFormats() {
        checkLowBit(InterpreterHloRunner::new);
    }

    private static void checkLowBit(Function<ExportedModel, HloRunner> open) {
        Function<String, Quant.Format> formats =
                name -> {
                    if (name.endsWith("ffn_gate_inp.weight")) {
                        return null; // f32 in Maple
                    }
                    if (name.startsWith("token_embd")) {
                        return Quant.Format.TQ1_0;
                    }
                    if (name.contains("attn_q.")) {
                        return Quant.Format.TQ2_0;
                    }
                    if (name.contains("attn_k.")) {
                        return Quant.Format.PTQ1_0;
                    }
                    if (name.contains("attn_v.")) {
                        return Quant.Format.Q1_0;
                    }
                    if (name.contains("_exps.") && !name.contains("down")) {
                        return Quant.Format.PQ2_0;
                    }
                    return Quant.Format.Q2_0; // attn_output (32: stays f32), ffn_down_exps (64)
                };
        check(config(256, 1f, 0.3f, 64), formats, " (raw low-bit formats, tied)", open);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(config(2.5f, 0.3f), false, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(config(1f, 0.3f), true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        checkLegacy(m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        checkLowBit(m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(config(2.5f, 0.3f), false, m -> new IreeHloRunner(m, config));
        check(config(1f, 0.3f), true, m -> new IreeHloRunner(m, config));
        checkLegacy(m -> new IreeHloRunner(m, config));
        checkLowBit(m -> new IreeHloRunner(m, config));
    }

    @Test
    void checkpointsMoveBothWays() {
        Maple.Configuration c = config(2.5f, 0.3f);
        try (Arena arena = Arena.ofShared()) {
            ExportedModel exported =
                    MapleHloExporter.export(c, new MapleHloExporter.Options(CONTEXT, 8, 1));
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena);
            Maple model = new Maple(c, null, Maple.loadWeights(ckpt.tensors(), c));
            LlmParity.checkpointsMoveBothWays(
                    "maple",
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
            Maple.Configuration c, boolean rawQ8Tied, Function<ExportedModel, HloRunner> open) {
        check(
                c,
                name ->
                        rawQ8Tied && !name.endsWith("ffn_gate_inp.weight") // f32 in Maple
                                ? Quant.Format.Q8_0
                                : null,
                rawQ8Tied ? " (raw Q8_0, tied)" : "",
                open);
    }

    /** {@code formats} non-null for every tensor ⇒ tied head. */
    private static void check(
            Maple.Configuration c,
            Function<String, Quant.Format> formats,
            String tag,
            Function<ExportedModel, HloRunner> open) {
        MapleHloExporter.Options options = new MapleHloExporter.Options(CONTEXT, 8, 1);
        boolean tied = !tag.isEmpty();
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            MapleHloExporter.export(c, options).manifest().weights(),
                            formats,
                            tied,
                            arena);
            java.util.Set<Quant.Format> expected =
                    tag.contains("legacy")
                            ? java.util.EnumSet.of(
                                    Quant.Format.Q4_0,
                                    Quant.Format.Q4_1,
                                    Quant.Format.Q5_0,
                                    Quant.Format.Q5_1,
                                    Quant.Format.MXFP4,
                                    Quant.Format.NVFP4)
                            : tag.contains("low-bit")
                                    ? java.util.EnumSet.of(
                                            Quant.Format.Q1_0,
                                            Quant.Format.Q2_0,
                                            Quant.Format.PQ2_0,
                                            Quant.Format.PTQ1_0,
                                            Quant.Format.TQ1_0,
                                            Quant.Format.TQ2_0)
                                    : null;
            if (expected != null) {
                System.out.println("maple raw formats: " + new java.util.TreeMap<>(ckpt.formats()));
                org.junit.jupiter.api.Assertions.assertEquals(
                        expected, java.util.EnumSet.copyOf(ckpt.formats().values()));
            }
            ExportedModel exported =
                    MapleHloExporter.export(c, options.withFormats(ckpt.formats()));
            Maple model = new Maple(c, null, Maple.loadWeights(ckpt.tensors(), c));
            LlmParity.run(
                    "maple" + tag,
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
