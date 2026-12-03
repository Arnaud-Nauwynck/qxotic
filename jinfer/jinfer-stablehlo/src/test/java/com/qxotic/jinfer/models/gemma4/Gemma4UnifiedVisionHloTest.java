package com.qxotic.jinfer.models.gemma4;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4UnifiedVisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4UnifiedVisionHloExporter.Config;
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
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * The Gemma 4 {@code gemma4uv} unified projector as a program ({@link
 * Gemma4UnifiedVisionHloExporter}, {@link HloGemma4Vision}) against the Java projector ({@link
 * Gemma4VisionUnified}, the CPU kernels) on the same random mmproj: images the budget resizes to
 * 2×2, 3×1 (padded into a larger entry) and 1×4 patches, and one too large.
 */
class Gemma4UnifiedVisionHloTest {

    /** 6-pixel patches (2 · merge 3), width 16, a 4-row table, → 12. */
    static final Config CONFIG = new Config(6, 16, 12, 4, 1e-6f);

    /** Tokens per image. */
    static final int BUDGET = 4;

    private static final Gemma4UnifiedVisionHloExporter.Options OPTIONS =
            new Gemma4UnifiedVisionHloExporter.Options(2, 4);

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
        ExportedModel e = Gemma4UnifiedVisionHloExporter.export(CONFIG, OPTIONS);
        assertEquals(
                List.of("vision_2", "vision_4"),
                e.manifest().entryPoints().stream().map(EntryPoint::function).toList());
        assertEquals(EntryPoint.Kind.VISION, e.manifest().entryPoints().get(0).kind());
        assertEquals(List.of(), e.manifest().state());
        assertThrows(IllegalArgumentException.class, () -> new Config(6, 16, 12, 4, 0f));
        // raster order, (x, y); no count argument
        Gemma4VisionInputs in = Gemma4VisionInputs.of(CONFIG, image(new Random(1), 18, 12), 6);
        assertEquals(6, in.patches());
        assertEquals(6, in.rows());
        assertArrayEquals(new int[] {0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1}, in.coords());
        try (Arena arena = Arena.ofConfined()) {
            assertEquals(2, in.arguments(arena, 8, false).size());
        }
    }

    private static void check(Function<ExportedModel, HloRunner> open) {
        ExportedModel exported = Gemma4UnifiedVisionHloExporter.export(CONFIG, OPTIONS);
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            Map<String, MemoryView<MemorySegment>> tensors =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena)
                            .tensors();
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            MediaProjector<Media.Image> java = javaProjector(tensors).atBudget(BUDGET);
            HloGemma4Vision hlo = new HloGemma4Vision(java, runner, CONFIG, BUDGET);
            String label = runner.getClass().getSimpleName();
            Random random = new Random(3);
            // 12x12 pixels: 2x2 patches, vision_4 exact
            compare(label + " square", java, hlo, image(random, 12, 12), 4);
            // 30x10: resized to 18x6, 3x1 patches padded into vision_4
            compare(label + " wide", java, hlo, image(random, 30, 10), 3);
            // 5x40 sliver: 6x24, 1x4 patches (the tallest the table holds)
            compare(label + " sliver", java, hlo, image(random, 5, 40), 4);
            // 18x18 at budget 9: 9 patches, larger than every entry
            HloGemma4Vision large =
                    new HloGemma4Vision(javaProjector(tensors).atBudget(9), runner, CONFIG, 9);
            assertThrows(IllegalStateException.class, () -> large.encode(image(random, 18, 18)));
        }
    }

    private static void compare(
            String label,
            MediaProjector<Media.Image> java,
            HloGemma4Vision hlo,
            Media.Image image,
            int rows) {
        assertEquals(rows, java.positions(image), label);
        assertEquals(rows, hlo.positions(image), label);
        float[] expected = Gemma4VisionHloTest.project(java, image);
        float[] actual = Gemma4VisionHloTest.project(hlo, image);
        assertEquals(rows * CONFIG.modelDim(), expected.length, label);
        double worst = 0;
        for (int i = 0; i < expected.length; i++) {
            worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
        }
        System.out.printf("%s: max |Δ| %.2e%n", label, worst);
        assertClose(expected, actual, 1e-5, 1e-5);
    }

    static Media.Image image(Random random, int width, int height) {
        return Gemma4VisionHloTest.image(random, width, height);
    }

    /** {@link Gemma4VisionUnified} on the same tensors. */
    static Gemma4VisionUnified javaProjector(Map<String, MemoryView<MemorySegment>> t) {
        Config c = CONFIG;
        return new Gemma4VisionUnified(
                c.patchSize(),
                c.visionDim(),
                c.modelDim(),
                c.positionSize(),
                c.rmsEps(),
                t.get("v.patch_embd.weight"),
                t.get("v.patch_embd.bias"),
                t.get("v.position_embd.weight"),
                t.get("mm.input_projection.weight"),
                t.get("v.patch_norm.1.weight"),
                t.get("v.patch_norm.1.bias"),
                t.get("v.patch_norm.2.weight"),
                t.get("v.patch_norm.2.bias"),
                t.get("v.patch_norm.3.weight"),
                t.get("v.patch_norm.3.bias"));
    }
}
