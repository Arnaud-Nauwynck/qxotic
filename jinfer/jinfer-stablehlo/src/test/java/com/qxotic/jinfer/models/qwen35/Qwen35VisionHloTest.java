package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35VisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35VisionHloExporter.Config;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35VisionInputs;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.serve.HloQwen35Vision;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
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
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * The Qwen3-VL tower as a program ({@link Qwen35VisionHloExporter}, {@link HloQwen35Vision})
 * against the Java tower ({@link Qwen35Vision}, the CPU kernels) on the same random mmproj: an
 * image at the position table's native grid (identity table, one exact entry), one off the grid
 * (bilinear table, padded into a larger entry) and one the Java geometry resizes first.
 */
class Qwen35VisionHloTest {

    /** patch 2, width 16 in 2 heads of 8, 2 layers, a 4×4 position table, merger 64 → 20 → 12. */
    static final Config CONFIG = new Config(2, 16, 12, 2, 24, 2, 4, 20, 1e-6f);

    private static final float[] MEAN = {0.48f, 0.46f, 0.41f};
    private static final float[] STD = {0.27f, 0.26f, 0.28f};

    private static final Qwen35VisionHloExporter.Options OPTIONS =
            new Qwen35VisionHloExporter.Options(16, 32);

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
        ExportedModel e = Qwen35VisionHloExporter.export(CONFIG, OPTIONS);
        assertEquals(
                List.of("vision_16", "vision_32"),
                e.manifest().entryPoints().stream().map(EntryPoint::function).toList());
        assertEquals(EntryPoint.Kind.VISION, e.manifest().entryPoints().get(0).kind());
        assertEquals(List.of(), e.manifest().state());
        assertThrows(IllegalArgumentException.class, () -> new Qwen35VisionHloExporter.Options(6));
        // 2x2-block-major order: four consecutive rows per merged cell, cells raster
        float[] pixels = new float[3 * 12 * 8];
        Qwen35VisionInputs in = Qwen35VisionInputs.of(CONFIG, pixels, 12, 8);
        assertEquals(24, in.patches());
        assertArrayEquals(
                new int[] {0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3},
                java.util.Arrays.copyOf(in.coords(), 12));
        assertThrows(
                IllegalArgumentException.class,
                () -> Qwen35VisionInputs.of(CONFIG, new float[3 * 10 * 8], 10, 8));
        try (HloRunner r = new InterpreterHloRunner(e)) {
            assertEquals(16, r.visionEntry(16).rows());
            assertEquals(32, r.visionEntry(17).rows());
            assertEquals(null, r.visionEntry(33));
        }
    }

    private static void check(Function<ExportedModel, HloRunner> open) {
        ExportedModel exported = Qwen35VisionHloExporter.export(CONFIG, OPTIONS);
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            Map<String, MemoryView<MemorySegment>> tensors =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena)
                            .tensors();
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            Qwen35Vision java = javaTower(tensors);
            HloQwen35Vision hlo = new HloQwen35Vision(java, runner, CONFIG, MEAN, STD);
            String label = runner.getClass().getSimpleName();
            Random random = new Random(3);
            // native grid 4x4 patches: vision_16, the table itself
            compare(label + " native", java, hlo, image(random, 8, 8), 4);
            // 6x4 patches: bilinear table, 24 patches padded into vision_32
            compare(label + " off-grid", java, hlo, image(random, 12, 8), 6);
            // 13x9 pixels: the geometry resizes to 12x8 first
            compare(label + " resized", java, hlo, image(random, 13, 9), 6);
            // 36 patches: larger than every entry
            assertThrows(IllegalStateException.class, () -> hlo.encode(image(random, 12, 12)));
        }
    }

    private static void compare(
            String label, Qwen35Vision java, HloQwen35Vision hlo, Media.Image image, int rows) {
        assertEquals(rows, java.positions(image), label);
        float[] expected = project(java, image);
        float[] chunked = project(hlo, image);
        assertEquals(rows * CONFIG.modelDim(), expected.length, label);
        double worst = 0;
        for (int i = 0; i < expected.length; i++) {
            worst = Math.max(worst, Math.abs(expected[i] - chunked[i]));
        }
        System.out.printf("%s: max |Δ| %.2e%n", label, worst);
        assertClose(expected, chunked, 1e-5, 1e-5);
    }

    /** The rows a projector delivers, in chunks of 3 rows, concatenated. */
    private static float[] project(
            com.qxotic.jinfer.media.MediaProjector<Media.Image> p, Media.Image image) {
        List<float[]> chunks = new ArrayList<>();
        p.project(
                image,
                3,
                v -> {
                    @SuppressWarnings("unchecked")
                    MemoryView<MemorySegment> view = (MemoryView<MemorySegment>) v;
                    float[] out = new float[Math.toIntExact(view.shape().size())];
                    Views.copyToArray(view, 0, out, 0, out.length, "rows");
                    chunks.add(out);
                });
        int n = chunks.stream().mapToInt(a -> a.length).sum();
        float[] all = new float[n];
        int at = 0;
        for (float[] c : chunks) {
            System.arraycopy(c, 0, all, at, c.length);
            at += c.length;
        }
        return all;
    }

    private static Media.Image image(Random random, int width, int height) {
        float[] v = new float[width * height * 3];
        for (int i = 0; i < v.length; i++) {
            v[i] = random.nextFloat();
        }
        return new Media.Image(v, height, width, 3);
    }

    /** {@link Qwen35Vision} on the same tensors, any image size from 1 to 64 merged rows. */
    static Qwen35Vision javaTower(Map<String, MemoryView<MemorySegment>> t) {
        Config c = CONFIG;
        Qwen35Vision.Layer[] layers = new Qwen35Vision.Layer[c.layerCount()];
        for (int l = 0; l < layers.length; l++) {
            String p = "v.blk." + l + ".";
            layers[l] =
                    new Qwen35Vision.Layer(
                            t.get(p + "ln1.weight"),
                            t.get(p + "ln1.bias"),
                            t.get(p + "attn_qkv.weight"),
                            t.get(p + "attn_qkv.bias"),
                            t.get(p + "attn_out.weight"),
                            t.get(p + "attn_out.bias"),
                            t.get(p + "ln2.weight"),
                            t.get(p + "ln2.bias"),
                            t.get(p + "ffn_up.weight"),
                            t.get(p + "ffn_up.bias"),
                            t.get(p + "ffn_down.weight"),
                            t.get(p + "ffn_down.bias"));
        }
        return new Qwen35Vision(
                c.patchSize(),
                c.visionDim(),
                c.modelDim(),
                c.headCount(),
                c.ffnDim(),
                2,
                c.positionSide(),
                c.normEps(),
                MEAN,
                STD,
                t.get("v.patch_embd.weight"),
                t.get("v.patch_embd.weight.1"),
                t.get("v.patch_embd.bias"),
                t.get("v.position_embd.weight"),
                t.get("v.post_ln.weight"),
                t.get("v.post_ln.bias"),
                new Qwen35Vision.Linear(
                        t.get("mm.0.weight"),
                        t.get("mm.0.bias"),
                        c.projectorDim(),
                        4 * c.visionDim()),
                new Qwen35Vision.Linear(
                        t.get("mm.2.weight"), t.get("mm.2.bias"), c.modelDim(), c.projectorDim()),
                layers,
                1,
                64);
    }
}
