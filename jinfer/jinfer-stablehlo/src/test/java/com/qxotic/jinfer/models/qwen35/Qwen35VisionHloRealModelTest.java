package com.qxotic.jinfer.models.qwen35;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.stablehlo.serve.HloQwen35Vision;
import com.qxotic.jinfer.stablehlo.serve.HloVision;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.type.FloatType;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Optional;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code -Djinfer.hlo.vision.mmproj} / {@code JINFER_HLO_VISION_MMPROJ}: a Qwen3.5 mmproj):
 * the real tower as a program ({@link HloVision}, f32 weights, backend {@code jinfer.hlo.backend},
 * default XLA) against the Java tower on a synthetic 112×112 image (64 patches, 16 rows) and a
 * 160×96 one (60 patches, padded into the same entry): rows within 2e-3 relative to their scale.
 */
class Qwen35VisionHloRealModelTest {

    private static String setting(String property, String env) {
        String v = System.getProperty(property);
        return v != null ? v : System.getenv(env);
    }

    @Test
    void towerAgrees() throws Exception {
        String mmproj = setting("jinfer.hlo.vision.mmproj", "JINFER_HLO_VISION_MMPROJ");
        assumeTrue(mmproj != null && Files.isRegularFile(Path.of(mmproj)), "no mmproj given");
        String backend = setting("jinfer.hlo.backend", "JINFER_HLO_BACKEND");
        backend = backend == null ? "xla" : backend;
        Path path = Path.of(mmproj);
        try (Arena arena = Arena.ofShared()) {
            Qwen35Vision java;
            try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
                GGUF gguf = ModelLoader.readGguf(channel, mmproj);
                java =
                        Qwen35Vision.loadModel(
                                path, gguf, ModelLoader.loadTensors(channel, gguf, arena));
            }
            Multimodal javaMedia =
                    new Multimodal() {
                        @Override
                        @SuppressWarnings("unchecked")
                        public <R extends Media> Optional<MediaProjector<R>> projector(Class<R> m) {
                            return m == Media.Image.class
                                    ? Optional.of((MediaProjector<R>) java)
                                    : Optional.empty();
                        }
                    };
            long t0 = System.nanoTime();
            Multimodal hloMedia =
                    HloVision.wrap(javaMedia, path, backend, new int[] {64}, FloatType.F32, arena);
            long t1 = System.nanoTime();
            HloQwen35Vision hlo =
                    (HloQwen35Vision) hloMedia.projector(Media.Image.class).orElseThrow();
            System.out.printf("vision program on %s: %.1f s%n", backend, (t1 - t0) / 1e9);
            for (int[] size : new int[][] {{112, 112}, {160, 96}}) {
                Media.Image image = image(size[0], size[1]);
                int rows = java.positions(image);
                long a = System.nanoTime();
                float[] expected = rows(java, image);
                long b = System.nanoTime();
                float[] actual = rows(hlo, image);
                long c = System.nanoTime();
                assertEquals(expected.length, actual.length);
                double worst = 0, scale = 0;
                for (int i = 0; i < expected.length; i++) {
                    worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
                    scale = Math.max(scale, Math.abs(expected[i]));
                }
                System.out.printf(
                        "%dx%d: %d rows, max |Δ| %.2e (max |row| %.2f), Java %.2f s, program"
                                + " %.2f s%n",
                        size[0], size[1], rows, worst, scale, (b - a) / 1e9, (c - b) / 1e9);
                assertTrue(worst <= 2e-3 * scale, "max |Δ| " + worst + " of " + scale);
            }
        }
    }

    private static float[] rows(MediaProjector<Media.Image> p, Media.Image image) {
        int n = p.positions(image);
        float[][] out = new float[1][];
        p.project(
                image,
                n,
                v ->
                        out[0] =
                                Views.toFloatArray(
                                        Views.castToSegmentBacked((MemoryView<?>) v, "rows"),
                                        "rows"));
        return out[0];
    }

    /** Coloured quadrants and a diagonal stripe (the serve test's image). */
    private static Media.Image image(int width, int height) {
        float[] pixels = new float[width * height * 3];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int i = (y * width + x) * 3;
                boolean stripe = Math.abs(x - y) < 6;
                pixels[i] = stripe ? 1f : (x < width / 2 ? 0.9f : 0.1f);
                pixels[i + 1] = stripe ? 1f : (y < height / 2 ? 0.8f : 0.2f);
                pixels[i + 2] = stripe ? 1f : ((x + y) % 32) / 31f;
            }
        }
        return new Media.Image(pixels, height, width, 3);
    }
}
