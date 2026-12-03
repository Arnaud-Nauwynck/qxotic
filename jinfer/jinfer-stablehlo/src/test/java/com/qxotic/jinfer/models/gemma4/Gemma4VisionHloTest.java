package com.qxotic.jinfer.models.gemma4;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter.Config;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionInputs;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.serve.HloGemma4Vision;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * The Gemma 4 {@code gemma4v} tower as a program ({@link Gemma4VisionHloExporter}, {@link
 * HloGemma4Vision}) against the Java tower ({@link Gemma4Vision}, the CPU kernels) on the same
 * random mmproj, with QAT clamps that bite and the standardization: images the budget resizes to
 * 2×2, 3×1 and 1×4 pooled cells (the last two padded into a larger entry), and one too large.
 */
class Gemma4VisionHloTest {

    /** Clamp scalars, with bounds tight enough to clip activations. */
    static final Map<String, Float> CLAMPS =
            Map.of(
                    "v.blk.0.attn_q.input_min", -0.6f,
                    "v.blk.0.attn_q.input_max", 0.5f,
                    "v.blk.1.attn_v.output_max", 0.2f,
                    "v.blk.0.ffn_down.output_min", -0.3f,
                    "v.blk.0.ffn_down.output_max", 0.3f,
                    "mm.input_projection.input_max", 0.8f,
                    "mm.input_projection.output_min", -0.4f);

    /** patch 2, width 16 in 2 heads of 8, ffn 24, 2 layers, 3×3 pooling, a 12-row table, → 12. */
    static final Config CONFIG =
            new Config(2, 16, 2, 24, 2, 12, 3, 12, 1e-6f, CLAMPS.keySet(), true);

    /** Tokens per image: 4 pooled cells. */
    static final int BUDGET = 4;

    private static final Gemma4VisionHloExporter.Options OPTIONS =
            new Gemma4VisionHloExporter.Options(18, 36).withRationalTanh();

    @Test
    void interpreter() {
        check(InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(m -> new IreeHloRunner(m, config));
    }

    @Test
    void manifestAndInputs() {
        ExportedModel e = Gemma4VisionHloExporter.export(CONFIG, OPTIONS);
        assertEquals(
                List.of("vision_18", "vision_36"),
                e.manifest().entryPoints().stream().map(EntryPoint::function).toList());
        assertEquals(EntryPoint.Kind.VISION, e.manifest().entryPoints().get(0).kind());
        assertEquals(List.of(), e.manifest().state());
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Gemma4VisionHloExporter.export(
                                CONFIG, new Gemma4VisionHloExporter.Options(12)));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new Config(
                                2,
                                16,
                                2,
                                24,
                                2,
                                12,
                                3,
                                12,
                                1e-6f,
                                Set.of("v.blk.0.ln1.input_min"),
                                false));
        // 3x3-block-major order: nine consecutive rows per pooled cell, cells raster; (x, y)
        Gemma4VisionInputs in = Gemma4VisionInputs.of(CONFIG, new float[3 * 12 * 6], 12, 6);
        assertEquals(18, in.patches());
        assertEquals(2, in.rows());
        assertArrayEquals(
                new int[] {0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1, 0, 2, 1, 2, 2, 2, 3, 0},
                java.util.Arrays.copyOf(in.coords(), 20));
        assertThrows(
                IllegalArgumentException.class,
                () -> Gemma4VisionInputs.of(CONFIG, new float[3 * 10 * 6], 10, 6));
        // targetSize as the port's VisionPreprocess
        for (int[] wh : new int[][] {{12, 12}, {30, 10}, {5, 40}, {640, 480}, {1, 1000}}) {
            assertArrayEquals(
                    VisionPreprocess.targetSize(wh[0], wh[1], 6, 280),
                    Gemma4VisionInputs.targetSize(wh[0], wh[1], 6, 280));
        }
    }

    private static void check(Function<ExportedModel, HloRunner> open) {
        ExportedModel exported = Gemma4VisionHloExporter.export(CONFIG, OPTIONS);
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            Map<String, MemoryView<MemorySegment>> tensors = tensors(exported, arena);
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            MediaProjector<Media.Image> java = javaTower(tensors).atBudget(BUDGET);
            HloGemma4Vision hlo = new HloGemma4Vision(java, runner, CONFIG, BUDGET);
            String label = runner.getClass().getSimpleName();
            Random random = new Random(3);
            // 12x12 pixels: 2x2 cells, 36 patches, vision_36 exact
            compare(label + " square", java, hlo, image(random, 12, 12), 4);
            // 30x10: resized to 18x6, 3x1 cells, 27 patches padded into vision_36
            compare(label + " wide", java, hlo, image(random, 30, 10), 3);
            // 5x40 sliver: 6x24, 1x4 cells, 36 patches (the tallest the table holds)
            compare(label + " sliver", java, hlo, image(random, 5, 40), 4);
            // 18x18: 3x3 cells at budget 9, 81 patches: larger than every entry
            HloGemma4Vision large =
                    new HloGemma4Vision(javaTower(tensors).atBudget(9), runner, CONFIG, 9);
            assertThrows(IllegalStateException.class, () -> large.encode(image(random, 18, 18)));
        }
    }

    /** Random weights for the slots, the clamp scalars set to {@link #CLAMPS}. */
    static Map<String, MemoryView<MemorySegment>> tensors(ExportedModel exported, Arena arena) {
        Map<String, MemoryView<MemorySegment>> tensors =
                LlmParity.checkpoint(exported.manifest().weights(), false, false, arena).tensors();
        var memory = MemoryAllocators.ofArena(arena);
        CLAMPS.forEach(
                (name, value) ->
                        tensors.put(name, Views.fromFloatArray(memory, new float[] {value})));
        return tensors;
    }

    private static void compare(
            String label,
            MediaProjector<Media.Image> java,
            HloGemma4Vision hlo,
            Media.Image image,
            int rows) {
        assertEquals(rows, java.positions(image), label);
        assertEquals(rows, hlo.positions(image), label);
        float[] expected = project(java, image);
        float[] actual = project(hlo, image);
        assertEquals(rows * CONFIG.modelDim(), expected.length, label);
        double worst = 0;
        for (int i = 0; i < expected.length; i++) {
            worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
        }
        System.out.printf("%s: max |Δ| %.2e%n", label, worst);
        assertClose(expected, actual, 1e-5, 1e-5);
    }

    /** The rows a projector delivers (one chunk: an image is one block), concatenated. */
    static float[] project(MediaProjector<Media.Image> p, Media.Image image) {
        List<float[]> chunks = new ArrayList<>();
        p.project(
                image,
                1024,
                v -> {
                    @SuppressWarnings("unchecked")
                    MemoryView<MemorySegment> view = (MemoryView<MemorySegment>) v;
                    float[] out = new float[Math.toIntExact(view.shape().size())];
                    Views.copyToArray(view, 0, out, 0, out.length, "rows");
                    chunks.add(out);
                });
        assertEquals(1, chunks.size());
        return chunks.get(0);
    }

    static Media.Image image(Random random, int width, int height) {
        float[] v = new float[width * height * 3];
        for (int i = 0; i < v.length; i++) {
            v[i] = random.nextFloat();
        }
        return new Media.Image(v, height, width, 3);
    }

    /** {@link Gemma4Vision} on the same tensors. */
    static Gemma4Vision javaTower(Map<String, MemoryView<MemorySegment>> t) {
        Config c = CONFIG;
        int d = c.visionDim(), f = c.ffnDim();
        Gemma4Vision.Layer[] layers = new Gemma4Vision.Layer[c.layerCount()];
        for (int l = 0; l < layers.length; l++) {
            String p = "v.blk." + l + ".";
            layers[l] =
                    new Gemma4Vision.Layer(
                            t.get(p + "ln1.weight"),
                            t.get(p + "ln2.weight"),
                            t.get(p + "attn_post_norm.weight"),
                            t.get(p + "ffn_post_norm.weight"),
                            t.get(p + "attn_q_norm.weight"),
                            t.get(p + "attn_k_norm.weight"),
                            Clamped.load(t, p + "attn_q", d, d),
                            Clamped.load(t, p + "attn_k", d, d),
                            Clamped.load(t, p + "attn_v", d, d),
                            Clamped.load(t, p + "attn_out", d, d),
                            Clamped.load(t, p + "ffn_gate", f, d),
                            Clamped.load(t, p + "ffn_up", f, d),
                            Clamped.load(t, p + "ffn_down", d, f));
        }
        return new Gemma4Vision(
                c.patchSize(),
                d,
                c.headCount(),
                f,
                c.modelDim(),
                c.merge(),
                c.positionSize(),
                c.normEps(),
                t.get("v.patch_embd.weight"),
                t.get("v.position_embd.weight"),
                t.get("v.std_bias"),
                t.get("v.std_scale"),
                Clamped.load(t, "mm.input_projection", c.modelDim(), d),
                layers);
    }
}
