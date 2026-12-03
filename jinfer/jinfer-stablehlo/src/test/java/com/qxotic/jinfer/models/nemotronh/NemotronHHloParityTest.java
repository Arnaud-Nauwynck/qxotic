package com.qxotic.jinfer.models.nemotronh;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.models.nemotronh.NemotronH.LayerType;
import com.qxotic.jinfer.stablehlo.models.nemotronh.NemotronHHloExporter;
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
 * Nemotron-H export ({@link NemotronHHloExporter}) against the Java {@code NemotronH}. Seven
 * layers: SSM, MoE, attention, MoE, SSM, SSM, MoE; Mamba2 with 4 heads of 8 in 2 groups (2 heads
 * per group), state size 16, 4-tap convs; attention with 4 query heads, 2 KV heads; 4 experts, top
 * 2. Variants:
 *
 * <ul>
 *   <li>plain: no conv bias, no selection bias, no shared expert, weights neither renormalized nor
 *       scaled;
 *   <li>full: conv biases, selection biases, a shared expert, renormalized weights × 2.5.
 * </ul>
 *
 * Every K/V cache, conv state and SSM state is compared with the Java state after the calls.
 */
class NemotronHHloParityTest {

    private static final int CONTEXT = 32;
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

    static NemotronH.Configuration config(Variant v) {
        return new NemotronH.Configuration(
                32, // embeddingLength
                7, // numberOfLayers
                4, // numberOfHeads
                2, // numberOfKeyValueHeads
                8, // headSize
                32, // vocabularySize
                64, // maxContextLength
                1e-5f,
                new LayerType[] {
                    LayerType.SSM,
                    LayerType.MOE,
                    LayerType.ATTENTION,
                    LayerType.MOE,
                    LayerType.SSM,
                    LayerType.SSM,
                    LayerType.MOE
                },
                32, // ssmInnerSize
                2, // ssmGroupCount
                4, // ssmTimeStepRank (heads)
                16, // ssmStateSize
                4, // ssmConvKernel
                4, // expertCount
                2, // expertUsedCount
                32, // expertFeedForwardLength
                48, // expertSharedFeedForwardLength
                v.full(), // expertWeightsNorm
                v.full() ? 2.5f : 1f); // expertWeightsScale
    }

    /** The checkpoint's tensor names for {@code v}: the optional weights it carries. */
    static Set<String> tensors(NemotronH.Configuration c, Variant v) {
        Set<String> names = new HashSet<>();
        for (Slot s :
                NemotronHHloExporter.export(c, new NemotronHHloExporter.Options(CONTEXT, 1))
                        .manifest()
                        .weights()) {
            names.add(s.name());
        }
        if (v.full()) {
            for (int l = 0; l < c.numberOfLayers(); l++) {
                String p = "blk." + l + ".";
                switch (c.layerTypes()[l]) {
                    case SSM -> names.add(p + "ssm_conv1d.bias");
                    case MOE -> {
                        names.add(p + "exp_probs_b.bias");
                        names.add(p + "ffn_up_shexp.weight");
                        names.add(p + "ffn_down_shexp.weight");
                    }
                    case ATTENTION -> {}
                }
            }
        }
        return names;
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
            NemotronH.Configuration c = config(v);
            try (Arena arena = Arena.ofShared()) {
                ExportedModel exported =
                        NemotronHHloExporter.export(
                                c,
                                new NemotronHHloExporter.Options(CONTEXT, 8, 1)
                                        .withTensors(tensors(c, v)));
                LlmParity.Checkpoint ckpt =
                        LlmParity.checkpoint(exported.manifest().weights(), false, false, arena);
                NemotronH model = new NemotronH(c, null, NemotronH.loadWeights(ckpt.tensors(), c));
                LlmParity.checkpointsMoveBothWays(
                        "nemotronh " + v,
                        model,
                        exported,
                        ckpt.tensors(),
                        NemotronHHloExporter.checkpoints(c),
                        new int[] {3, 1, 4, 1, 5, 9, 2},
                        new int[] {6, 5, 3, 5, 8},
                        5e-4);
            }
        }
    }

    private static void check(
            Variant v, boolean rawQ8Tied, Moe.Impl impl, Function<ExportedModel, HloRunner> open) {
        NemotronH.Configuration c = config(v);
        NemotronHHloExporter.Options options =
                new NemotronHHloExporter.Options(CONTEXT, 8, 1)
                        .withMoe(impl)
                        .withTensors(tensors(c, v));
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            NemotronHHloExporter.export(c, options).manifest().weights(),
                            rawQ8Tied,
                            rawQ8Tied,
                            arena);
            ExportedModel exported =
                    NemotronHHloExporter.export(c, options.withFormats(ckpt.formats()));
            NemotronH model = new NemotronH(c, null, NemotronH.loadWeights(ckpt.tensors(), c));
            LlmParity.run(
                    "nemotronh " + v + " " + impl + (rawQ8Tied ? " (raw Q8_0, tied)" : ""),
                    model,
                    exported,
                    ckpt.tensors(),
                    open,
                    CALLS,
                    5e-4,
                    (state, runner) -> compareState(c, state, runner));
        }
    }

    /** Every attention layer's f16 caches and every SSM layer's states, against the runner's. */
    static void compareState(NemotronH.Configuration c, NemotronH.State state, HloRunner runner) {
        List<Slot> slots = runner.manifest().state();
        List<float[]> values = runner.state();
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            switch (c.layerTypes()[l]) {
                case ATTENTION -> {
                    assertEquals(p + "key_cache", slots.get(i).name());
                    assertClose(Hlo.f16ToFloats(state.keyCache[l]), values.get(i++), 2e-3, 2e-3);
                    assertClose(Hlo.f16ToFloats(state.valueCache[l]), values.get(i++), 2e-3, 2e-3);
                }
                case SSM -> {
                    assertEquals(p + "conv_state", slots.get(i).name());
                    assertClose(
                            Views.toFloatArray(state.convState[l], "conv"),
                            values.get(i++),
                            2e-3,
                            2e-3);
                    assertEquals(p + "ssm_state", slots.get(i).name());
                    assertClose(
                            Views.toFloatArray(state.recurrentState[l], "ssm"),
                            values.get(i++),
                            2e-3,
                            2e-3);
                }
                case MOE -> {}
            }
        }
        assertEquals(slots.size(), i);
    }
}
