package com.qxotic.jinfer.models.lfm3;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.lfm3.Lfm3HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * LFM3 export ({@link Lfm3HloExporter}) against the Java {@code Lfm3}. Seven layers: conv, sliding
 * attention, conv, full attention, conv, sliding attention, conv (2 KV heads, head size 8, window 4
 * so the rings wrap), so a batch read at its last row takes the Java model's lazy tail; the full
 * layers rotate only the first 2 of 4 lane pairs ({@code rope_freqs} 1, 1, 1e30, 1e30). Variants:
 * plain, and with post-norms (even layers) and FFN scales (every layer). Every K/V cache (rings
 * included) and conv state is compared with the Java state after the calls.
 */
class Lfm3HloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    static Lfm3.Configuration config() {
        return new Lfm3.Configuration(
                32, // embeddingLength
                64, // feedForwardLength
                7, // numberOfLayers
                4, // numberOfHeads
                new int[] {0, 2, 0, 2, 0, 2, 0}, // KV heads; 0 = short conv
                new boolean[] {false, true, false, false, false, true, false},
                8, // headSize
                32, // vocabularySize
                64, // maxContextLength
                1e-5f,
                10_000f, // ropeTheta (full layers)
                5_000f, // ropeThetaSwa
                4, // slidingWindow
                3, // shortConvLCache
                true);
    }

    /**
     * The checkpoint's tensor names: with {@code extras}, post-norms on the even layers and FFN
     * scales on every layer.
     */
    static Set<String> tensors(Lfm3.Configuration c, boolean extras) {
        Set<String> names = new HashSet<>();
        for (Slot s :
                Lfm3HloExporter.export(c, new Lfm3HloExporter.Options(CONTEXT, 1))
                        .manifest()
                        .weights()) {
            names.add(s.name());
        }
        if (extras) {
            for (int l = 0; l < c.numberOfLayers(); l++) {
                String p = "blk." + l + ".";
                if (l % 2 == 0) { // a post-norm would cancel the output scale of its layer
                    names.add(p + "post_attention_norm.weight");
                    names.add(p + "post_ffw_norm.weight");
                }
                names.add(p + "ffn_gate.scale");
                names.add(p + "ffn_up.scale");
                names.add(p + "ffn_down.scale");
            }
        }
        return names;
    }

    @Test
    void interpreter() {
        check(false, false, false, InterpreterHloRunner::new);
        check(true, false, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(true, true, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterLinearCaches() {
        check(true, false, true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        var config = com.qxotic.jota.runtime.xla.XlaConfig.fromEnvironment();
        assumeTrue(
                com.qxotic.jota.runtime.xla.XlaPlugin.configured(config).isPresent(),
                "no PJRT plugin");
        Function<ExportedModel, HloRunner> open =
                m -> new XlaHloRunner(m, com.qxotic.jota.runtime.xla.XlaPlugin.load(config), null);
        check(false, true, false, open);
        check(true, false, false, open);
    }

    @Test
    void iree() {
        var config = com.qxotic.jota.runtime.iree.IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        Function<ExportedModel, HloRunner> open = m -> new IreeHloRunner(m, config);
        check(false, true, false, open);
        check(true, false, false, open);
    }

    @Test
    void checkpointsMoveBothWays() {
        Lfm3.Configuration c = config();
        try (Arena arena = Arena.ofShared()) {
            Lfm3HloExporter.Options options =
                    new Lfm3HloExporter.Options(CONTEXT, 8, 1).withTensors(tensors(c, true));
            Model m = model(c, options, false, arena);
            LlmParity.checkpointsMoveBothWays(
                    "lfm3",
                    m.model(),
                    m.exported(),
                    m.tensors(),
                    Lfm3HloExporter.checkpoints(c),
                    new int[] {3, 1, 4, 1, 5, 9, 2},
                    new int[] {6, 5, 3, 5, 8},
                    5e-4);
        }
    }

    record Model(
            Lfm3 model, ExportedModel exported, Map<String, MemoryView<MemorySegment>> tensors) {}

    /** A random checkpoint, the Java model loaded from it, and its export. */
    static Model model(
            Lfm3.Configuration c, Lfm3HloExporter.Options options, boolean rawQ8Tied, Arena arena) {
        LlmParity.Checkpoint ckpt =
                LlmParity.checkpoint(
                        Lfm3HloExporter.export(c, options).manifest().weights(),
                        rawQ8Tied,
                        rawQ8Tied,
                        arena);
        Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>(ckpt.tensors());
        var memory = MemoryAllocators.ofArena(arena);
        // partial RoPE on the full layers: the last two lane pairs never rotate
        tensors.put(
                "rope_freqs.weight",
                Views.fromFloatArray(memory, new float[] {1f, 1f, 1e30f, 1e30f})
                        .view(Shape.flat(4)));
        // FFN scales away from 1 (the random weights would give any sign)
        float[] scales = {0.7f, 1.3f, 0.9f};
        String[] names = {"ffn_gate.scale", "ffn_up.scale", "ffn_down.scale"};
        for (int l = 0; l < c.numberOfLayers(); l++) {
            for (int i = 0; i < names.length; i++) {
                String name = "blk." + l + "." + names[i];
                if (tensors.containsKey(name)) {
                    tensors.put(
                            name,
                            Views.fromFloatArray(memory, new float[] {scales[i] + 0.05f * l})
                                    .view(Shape.flat(1)));
                }
            }
        }
        Lfm3 model = newModel(c, tensors);
        ExportedModel exported =
                Lfm3HloExporter.export(
                        c,
                        options.withFormats(ckpt.formats())
                                .withRope(model.weights().ropeFull(), model.weights().ropeSwa()));
        return new Model(model, exported, tensors);
    }

    /** {@code Lfm3}'s private constructor, as {@code Lfm3.loadModel} calls it after the GGUF. */
    static Lfm3 newModel(Lfm3.Configuration c, Map<String, MemoryView<MemorySegment>> tensors) {
        try {
            Method scales = Lfm3.class.getDeclaredMethod("ffnScales", Map.class, int.class);
            scales.setAccessible(true);
            Constructor<Lfm3> ctor =
                    Lfm3.class.getDeclaredConstructor(
                            Lfm3.Configuration.class,
                            Tokenizer.class,
                            Lfm3.Weights.class,
                            float[][].class,
                            Lfm3Vision.class,
                            Lfm3Audio.class,
                            Lfm3Speech.class);
            ctor.setAccessible(true);
            return ctor.newInstance(
                    c,
                    null,
                    Lfm3.loadWeights(tensors, c),
                    scales.invoke(null, tensors, c.numberOfLayers()),
                    null,
                    null,
                    null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    private static void check(
            boolean extras,
            boolean rawQ8Tied,
            boolean linearCaches,
            Function<ExportedModel, HloRunner> open) {
        Lfm3.Configuration c = config();
        Lfm3HloExporter.Options options =
                new Lfm3HloExporter.Options(CONTEXT, 8, 1).withTensors(tensors(c, extras));
        if (linearCaches) {
            options = options.withLinearCaches();
        }
        try (Arena arena = Arena.ofShared()) {
            Model m = model(c, options, rawQ8Tied, arena);
            LlmParity.run(
                    "lfm3"
                            + (extras ? " (post-norms, scales)" : "")
                            + (rawQ8Tied ? " (raw Q8_0, tied)" : "")
                            + (linearCaches ? " (linear caches)" : ""),
                    m.model(),
                    m.exported(),
                    m.tensors(),
                    open,
                    CALLS,
                    5e-4,
                    (state, runner) -> compareState(c, state, runner, linearCaches));
        }
    }

    /**
     * Every attention layer's f16 caches (rings included; with {@code linearRunner} only the layers
     * of equal size) and every conv layer's state, against the runner's.
     */
    static void compareState(
            Lfm3.Configuration c, Lfm3.State state, HloRunner runner, boolean linearRunner) {
        List<Slot> slots = runner.manifest().state();
        List<float[]> values = runner.state();
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isShortConv(l)) {
                assertEquals(p + "conv_state", slots.get(i).name());
                assertClose(
                        Views.toFloatArray(state.shortConvState[l], "conv"),
                        values.get(i++),
                        2e-3,
                        2e-3);
            } else {
                assertEquals(p + "key_cache", slots.get(i).name());
                float[] k = Hlo.f16ToFloats(state.keyCache[l]);
                float[] v = Hlo.f16ToFloats(state.valueCache[l]);
                if (linearRunner && k.length != values.get(i).length) {
                    i += 2;
                    continue;
                }
                assertClose(k, values.get(i++), 2e-3, 2e-3);
                assertClose(v, values.get(i++), 2e-3, 2e-3);
            }
        }
        assertEquals(slots.size(), i);
    }
}
