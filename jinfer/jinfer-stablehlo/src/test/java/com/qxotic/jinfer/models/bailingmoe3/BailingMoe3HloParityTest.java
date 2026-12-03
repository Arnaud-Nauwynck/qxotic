package com.qxotic.jinfer.models.bailingmoe3;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.stablehlo.models.bailingmoe3.BailingMoe3HloExporter;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * BailingMoE3 export ({@link BailingMoe3HloExporter}) against the Java {@code BailingMoe3}. Five
 * layers: KDA (dense FFN), MLA, KDA, KDA, MLA (MoE FFNs); 4 heads, KDA head 8, 4-tap convs; MLA
 * latent 16 + RoPE 8, no-RoPE query part 8, value heads 8; 8 experts in 4 groups, 2 groups kept,
 * top 2. Variants:
 *
 * <ul>
 *   <li>plain: safe KDA gate, direct Q projection, plain RoPE, no clamps, weights neither
 *       renormalized nor scaled, no MTP;
 *   <li>full: legacy KDA gate ({@code a·softplus}), low-rank Q ({@code q_a}, norm, {@code q_b}),
 *       YaRN, expert / shared clamps (one layer unclamped), renormalized weights × 2.5.
 * </ul>
 *
 * Every latent cache, recurrent state and conv state is compared with the Java state after the
 * calls. A NextN (MTP) layer is not exported ({@link #nextnLayerIsNotExported}): the Java model
 * cannot ingest such a checkpoint today ({@code synchronizeMtp}'s gemm on a 3-D buffer).
 *
 * <p>Bounds: {@link #ATOL} ({@link #ATOL_Q8} with raw Q8_0 weights) absolute + 1e-3 relative on the
 * logits, {@link #STATE_TOL} on the state. The Java SiLUs (KDA convs, SwiGLU, experts) are a
 * rational tanh approximation ({@code Ops.siluVec}, within ~1.9e-5 of the sigmoid) and the program
 * computes the exact function. Measured on the logits: f32 up to 9.8e-5 with this class alone and
 * up to 7.1e-4 after the module's other tests (the Java kernels' results move while the JIT warms
 * up); raw Q8_0 (larger random weights, larger activations) up to 2.2e-3; and 5 f16 ulps on one
 * latent cache entry. With the kernel's approximation emulated in the program (an experiment,
 * 2026-12-03) every variant agreed within 2.7e-5 and every state slot matched, so the gap is that
 * approximation, not the export; a 1e-6 relative perturbation of the embeddings moves the Java
 * logits by 7e-7 (not chaos). Wiring mistakes move the logits by 0.016 or more (mutation checks).
 */
class BailingMoe3HloParityTest {

    private static final int CONTEXT = 32;
    private static final double ATOL = 2e-3, ATOL_Q8 = 3e-3, STATE_TOL = 4e-3;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    record Variant(String name, boolean full) {
        @Override
        public String toString() {
            return name;
        }
    }

    static final Variant PLAIN = new Variant("plain", false);
    static final Variant FULL = new Variant("full", true);

    static BailingMoe3.Configuration config(Variant v) {
        return config(v, false);
    }

    static BailingMoe3.Configuration config(Variant v, boolean nextn) {
        int layers = 5, stored = layers + (nextn ? 1 : 0);
        boolean[] attention = new boolean[stored];
        attention[1] = attention[4] = true;
        if (nextn) {
            attention[layers] = true;
        }
        float[] expertClamp = new float[stored], sharedClamp = new float[stored];
        if (v.full()) {
            Arrays.fill(expertClamp, 0.25f);
            Arrays.fill(sharedClamp, 0.3f);
            expertClamp[2] = 0f; // one layer unclamped
        }
        return new BailingMoe3.Configuration(
                32, // embeddingLength
                layers,
                nextn ? 1 : 0, // nextnPredictLayers
                4, // numberOfHeads
                32, // vocabularySize
                64, // maxContextLength
                1e-5f,
                10000f, // ropeTheta
                8, // ropeDimensionCount
                attention,
                8, // kdaHeadDim
                4, // convKernel
                !v.full(), // safeKdaGate
                -5f, // kdaGateLowerBound
                v.full() ? 16 : 0, // qLoraRank
                16, // kvLoraRank
                8, // qkNopeDim
                8, // mlaValueHeadDim
                48, // feedForwardLength
                1, // denseLeadingLayers
                8, // expertCount
                2, // expertUsedCount
                4, // expertGroupCount
                2, // expertGroupCountUsed
                32, // expertFeedForwardLength
                32, // sharedFeedForwardLength
                v.full(), // normalizeExpertWeights
                v.full() ? 2.5f : 1f, // expertWeightsScale
                expertClamp,
                sharedClamp);
    }

    static RoPE.Schedule rope(Variant v) {
        return v.full()
                ? RoPE.yarn(8, 10000, 4f, 16, 32f, 1f, 1f, 1f / (1f + 0.1f * (float) Math.log(4)))
                : RoPE.plain(8, 10000);
    }

    /** A NextN layer leaves the program as it is without it, and checkpoints are refused. */
    @Test
    void nextnLayerIsNotExported() {
        var options = new BailingMoe3HloExporter.Options(CONTEXT, 8, 1).withRope(rope(FULL));
        ExportedModel with = BailingMoe3HloExporter.export(config(FULL, true), options);
        ExportedModel without = BailingMoe3HloExporter.export(config(FULL, false), options);
        assertEquals(without.manifest().weights(), with.manifest().weights());
        assertEquals(without.manifest().state(), with.manifest().state());
        assertEquals(
                com.qxotic.jota.stablehlo.text.MlirPrinter.print(without.program()),
                com.qxotic.jota.stablehlo.text.MlirPrinter.print(with.program()));
        org.junit.jupiter.api.Assertions.assertThrows(
                UnsupportedOperationException.class,
                () -> BailingMoe3HloExporter.checkpoints(config(FULL, true)));
    }

    @Test
    void interpreterPlain() {
        check(PLAIN, false, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void interpreterFull() {
        check(FULL, false, Moe.Impl.AUTO, InterpreterHloRunner::new);
        check(FULL, false, Moe.Impl.GATHER, InterpreterHloRunner::new);
        check(FULL, false, Moe.Impl.DENSE, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(FULL, true, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        Function<ExportedModel, HloRunner> open =
                m -> new XlaHloRunner(m, XlaPlugin.load(config), null);
        check(PLAIN, true, Moe.Impl.AUTO, open);
        check(FULL, false, Moe.Impl.AUTO, open);
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        Function<ExportedModel, HloRunner> open = m -> new IreeHloRunner(m, config);
        check(PLAIN, true, Moe.Impl.AUTO, open);
        check(FULL, false, Moe.Impl.AUTO, open);
    }

    @Test
    void checkpointsMoveBothWays() {
        for (Variant v : new Variant[] {PLAIN, FULL}) {
            BailingMoe3.Configuration c = config(v);
            try (Arena arena = Arena.ofShared()) {
                ExportedModel exported =
                        BailingMoe3HloExporter.export(
                                c,
                                new BailingMoe3HloExporter.Options(CONTEXT, 8, 1)
                                        .withRope(rope(v)));
                LlmParity.Checkpoint ckpt =
                        LlmParity.checkpoint(exported.manifest().weights(), false, false, arena);
                BailingMoe3 model =
                        new BailingMoe3(
                                c, null, BailingMoe3.loadWeights(ckpt.tensors(), c, rope(v)));
                LlmParity.checkpointsMoveBothWays(
                        "bailingmoe3 " + v,
                        model,
                        exported,
                        ckpt.tensors(),
                        BailingMoe3HloExporter.checkpoints(c),
                        new int[] {3, 1, 4, 1, 5, 9, 2},
                        new int[] {6, 5, 3, 5, 8},
                        ATOL);
            }
        }
    }

    private static void check(
            Variant v, boolean rawQ8Tied, Moe.Impl impl, Function<ExportedModel, HloRunner> open) {
        BailingMoe3.Configuration c = config(v);
        BailingMoe3HloExporter.Options options =
                new BailingMoe3HloExporter.Options(CONTEXT, 8, 1).withMoe(impl).withRope(rope(v));
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            BailingMoe3HloExporter.export(c, options).manifest().weights(),
                            rawQ8Tied,
                            rawQ8Tied,
                            arena);
            ExportedModel exported =
                    BailingMoe3HloExporter.export(c, options.withFormats(ckpt.formats()));
            BailingMoe3 model =
                    new BailingMoe3(c, null, BailingMoe3.loadWeights(ckpt.tensors(), c, rope(v)));
            LlmParity.run(
                    "bailingmoe3 " + v + " " + impl + (rawQ8Tied ? " (raw Q8_0, tied)" : ""),
                    model,
                    exported,
                    ckpt.tensors(),
                    open,
                    CALLS,
                    rawQ8Tied ? ATOL_Q8 : ATOL,
                    (state, runner) -> compareState(c, state, runner));
        }
    }

    /** Every latent cache and KDA state, against the runner's. */
    static void compareState(
            BailingMoe3.Configuration c, BailingMoe3.State state, HloRunner runner) {
        List<Slot> slots = runner.manifest().state();
        List<float[]> values = runner.state();
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isAttention()[l]) {
                assertEquals(p + "kv_cache", slots.get(i).name());
                assertClose(
                        Hlo.f16ToFloats(state.attentionCache[l]),
                        values.get(i++),
                        STATE_TOL,
                        STATE_TOL);
            } else {
                assertEquals(p + "ssm_state", slots.get(i).name());
                assertClose(
                        Views.toFloatArray(state.recurrentState[l], "ssm"),
                        values.get(i++),
                        STATE_TOL,
                        STATE_TOL);
                for (var conv :
                        List.of(state.qConvState[l], state.kConvState[l], state.vConvState[l])) {
                    assertClose(
                            Views.toFloatArray(conv, "conv"),
                            values.get(i++),
                            STATE_TOL,
                            STATE_TOL);
                }
            }
        }
        assertEquals(slots.size(), i);
    }
}
