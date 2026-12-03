package com.qxotic.jinfer.models.lfm2;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.lfm2.Lfm2HloExporter;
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
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * LFM2 export ({@link Lfm2HloExporter}) against the Java {@code Lfm2}. Six layers: conv, attention
 * (2 KV heads), conv, attention (1 KV head), conv, conv, so a batch read at its last row takes the
 * Java model's lazy tail (5 rows past the last attention layer); 3-tap short convs; per-layer FFN
 * widths. Variants:
 *
 * <ul>
 *   <li>dense ({@code lfm2}), no logit soft-cap;
 *   <li>MoE ({@code lfm2moe}) from layer 2: sigmoid gating with a selection-only bias, post-norms
 *       on every layer, no {@code attn_v} on layer 3 (V = the K projection), {@code output_norm},
 *       logits soft-capped at 3;
 *   <li>MoE with softmax gating and no bias.
 * </ul>
 *
 * Every K/V cache and conv state is compared with the Java state after the calls.
 */
class Lfm2HloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    /** Which optional features a test model has. */
    record Variant(
            String name,
            boolean moe,
            boolean sigmoid,
            boolean bias,
            boolean postNorms,
            boolean noValue,
            boolean outputNorm,
            float softcap) {
        @Override
        public String toString() {
            return name;
        }
    }

    static final Variant DENSE = new Variant("dense", false, false, false, false, false, false, 0f);
    static final Variant MOE_SIGMOID_BIAS =
            new Variant("moe-sigmoid-bias", true, true, true, true, true, true, 3f);
    static final Variant MOE_SOFTMAX =
            new Variant("moe-softmax", true, false, false, false, false, false, 0f);

    static Lfm2.Configuration config(Variant v) {
        boolean moe = v.moe();
        return new Lfm2.Configuration(
                32, // embeddingLength
                new int[] {48, 64, 32, 48, 64, 32}, // feedForwardLength per layer
                6, // numberOfLayers
                4, // numberOfHeads (headSize 8)
                new int[] {0, 2, 0, 1, 0, 0}, // KV heads; 0 = short conv
                32, // vocabularySize
                64, // maxContextLength
                1e-5f,
                10_000f,
                8, // headSize
                v.softcap(), // logitSoftcapping
                3, // shortConvLCache
                moe ? 4 : 0, // expertCount
                moe ? 2 : 0, // expertUsedCount
                moe ? 32 : 0, // expertFeedForwardLength
                moe ? 2 : 6, // leadingDenseBlockCount
                v.sigmoid() ? 2 : 1, // expertGatingFunc
                true,
                0,
                0);
    }

    /** The checkpoint's tensor names for {@code v}: the optional weights it carries. */
    static Set<String> tensors(Lfm2.Configuration c, Variant v) {
        Set<String> names = new HashSet<>();
        for (Slot s :
                Lfm2HloExporter.export(c, new Lfm2HloExporter.Options(CONTEXT, 1))
                        .manifest()
                        .weights()) {
            names.add(s.name());
        }
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (v.postNorms()) {
                names.add(p + "post_attention_norm.weight");
                names.add(p + "post_ffw_norm.weight");
            }
            if (v.bias() && c.isMoELayer(l)) {
                names.add(p + "exp_probs_b.bias");
            }
        }
        if (v.noValue()) {
            names.remove("blk.3.attn_v.weight");
        }
        if (v.outputNorm()) {
            names.remove("token_embd_norm.weight");
            names.add("output_norm.weight");
        }
        return names;
    }

    @Test
    void interpreterDense() {
        check(DENSE, false, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void interpreterDenseRawQ8Tied() {
        check(DENSE, true, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void interpreterMoe() {
        check(MOE_SIGMOID_BIAS, false, Moe.Impl.AUTO, InterpreterHloRunner::new);
        check(MOE_SIGMOID_BIAS, false, Moe.Impl.GATHER, InterpreterHloRunner::new);
        check(MOE_SOFTMAX, false, Moe.Impl.DENSE, InterpreterHloRunner::new);
    }

    @Test
    void interpreterMoeRawQ8Tied() {
        check(MOE_SIGMOID_BIAS, true, Moe.Impl.AUTO, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        Function<ExportedModel, HloRunner> open =
                m -> new XlaHloRunner(m, XlaPlugin.load(config), null);
        check(DENSE, true, Moe.Impl.AUTO, open);
        check(MOE_SIGMOID_BIAS, false, Moe.Impl.AUTO, open);
        check(MOE_SOFTMAX, true, Moe.Impl.AUTO, open);
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        Function<ExportedModel, HloRunner> open = m -> new IreeHloRunner(m, config);
        check(DENSE, true, Moe.Impl.AUTO, open);
        check(MOE_SIGMOID_BIAS, false, Moe.Impl.AUTO, open);
        check(MOE_SOFTMAX, true, Moe.Impl.AUTO, open);
    }

    @Test
    void checkpointsMoveBothWays() {
        for (Variant v : new Variant[] {DENSE, MOE_SIGMOID_BIAS}) {
            Lfm2.Configuration c = config(v);
            try (Arena arena = Arena.ofShared()) {
                ExportedModel exported =
                        Lfm2HloExporter.export(
                                c,
                                new Lfm2HloExporter.Options(CONTEXT, 8, 1)
                                        .withTensors(tensors(c, v)));
                LlmParity.Checkpoint ckpt =
                        LlmParity.checkpoint(exported.manifest().weights(), false, false, arena);
                Lfm2 model = new Lfm2(c, null, Lfm2.loadWeights(ckpt.tensors(), c));
                LlmParity.checkpointsMoveBothWays(
                        "lfm2 " + v,
                        model,
                        exported,
                        ckpt.tensors(),
                        Lfm2HloExporter.checkpoints(c),
                        new int[] {3, 1, 4, 1, 5, 9, 2},
                        new int[] {6, 5, 3, 5, 8},
                        5e-4);
            }
        }
    }

    private static void check(
            Variant v, boolean rawQ8Tied, Moe.Impl impl, Function<ExportedModel, HloRunner> open) {
        Lfm2.Configuration c = config(v);
        Lfm2HloExporter.Options options =
                new Lfm2HloExporter.Options(CONTEXT, 8, 1).withMoe(impl).withTensors(tensors(c, v));
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            Lfm2HloExporter.export(c, options).manifest().weights(),
                            rawQ8Tied,
                            rawQ8Tied,
                            arena);
            ExportedModel exported = Lfm2HloExporter.export(c, options.withFormats(ckpt.formats()));
            Lfm2 model = new Lfm2(c, null, Lfm2.loadWeights(ckpt.tensors(), c));
            LlmParity.run(
                    "lfm2 " + v + " " + impl + (rawQ8Tied ? " (raw Q8_0, tied)" : ""),
                    model,
                    exported,
                    ckpt.tensors(),
                    open,
                    CALLS,
                    5e-4,
                    (state, runner) -> compareState(c, state, runner));
        }
    }

    /** Every attention layer's f16 caches and every conv layer's state, against the runner's. */
    static void compareState(Lfm2.Configuration c, Lfm2.State state, HloRunner runner) {
        List<Slot> slots = runner.manifest().state();
        List<float[]> values = runner.state();
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isRecurrentLayer(l)) {
                assertEquals(p + "conv_state", slots.get(i).name());
                assertClose(
                        Views.toFloatArray(state.shortConvState[l], "conv"),
                        values.get(i++),
                        2e-3,
                        2e-3);
            } else {
                assertEquals(p + "key_cache", slots.get(i).name());
                assertClose(Hlo.f16ToFloats(state.keyCache[l]), values.get(i++), 2e-3, 2e-3);
                assertClose(Hlo.f16ToFloats(state.valueCache[l]), values.get(i++), 2e-3, 2e-3);
            }
        }
        assertEquals(slots.size(), i);
    }
}
