package com.qxotic.jinfer.models.gemma4;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4UnifiedVisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter.Config;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.serve.HloGemma4Vision;
import com.qxotic.jinfer.stablehlo.serve.HloVision;
import com.qxotic.jinfer.stablehlo.testing.RandomWeights;
import com.qxotic.jota.stablehlo.type.FloatType;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link HloVision#wrap} on a {@code gemma4v} mmproj written to disk: the geometry read from its
 * metadata, the clamps and the standardization from its tensor names, the 4-D patch kernel
 * flattened, the image budget the port's ({@code jinfer.gemma4.imageTokenBudget}, 280 here). With
 * {@code proj_scale_factor = 1} a 280-token image is 256 patches, small enough for the interpreter.
 */
class Gemma4VisionWrapTest {

    /** patch 2, width 16 in 2 heads of 8, ffn 24, 1 layer, no pooling, a 20-row table, → 12. */
    static final Config CONFIG =
            new Config(
                    2,
                    16,
                    2,
                    24,
                    1,
                    12,
                    1,
                    20,
                    1e-6f,
                    java.util.Set.of(
                            "v.blk.0.attn_k.input_max",
                            "v.blk.0.ffn_up.output_min",
                            "mm.input_projection.output_max"),
                    true);

    static final Map<String, Float> CLAMPS =
            Map.of(
                    "v.blk.0.attn_k.input_max", 0.4f,
                    "v.blk.0.ffn_up.output_min", -0.2f,
                    "mm.input_projection.output_max", 0.5f);

    @Test
    void wrapsTheImageProjector(@TempDir Path dir) throws IOException {
        Path mmproj = dir.resolve("mmproj-gemma4v.gguf");
        write(mmproj);
        try (Arena arena = Arena.ofShared()) {
            Gemma4Vision java = Gemma4Vision.loadModel(mmproj, arena);
            Multimodal port =
                    new Multimodal() {
                        @Override
                        @SuppressWarnings("unchecked")
                        public <R extends Media> Optional<MediaProjector<R>> projector(
                                Class<R> modality) {
                            return modality == Media.Image.class
                                    ? Optional.of((MediaProjector<R>) java)
                                    : Optional.empty();
                        }
                    };
            Multimodal wrapped =
                    HloVision.wrap(
                            port,
                            mmproj,
                            "interpreter",
                            new int[] {256, 288},
                            FloatType.F32,
                            arena);
            MediaProjector<Media.Image> images = wrapped.projector(Media.Image.class).orElseThrow();
            assertInstanceOf(HloGemma4Vision.class, images);
            assertEquals(Optional.empty(), wrapped.projector(Media.Audio.class));
            Random random = new Random(5);
            // 5x5 pixels: 16x16 cells at 280 tokens, 256 patches (vision_256)
            Media.Image square = Gemma4VisionHloTest.image(random, 5, 5);
            assertEquals(256, java.positions(square));
            assertEquals(java.planId(), images.planId());
            float[] expected = Gemma4VisionHloTest.project(java, square);
            float[] actual = Gemma4VisionHloTest.project(images, square);
            double worst = 0;
            for (int i = 0; i < expected.length; i++) {
                worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
            }
            System.out.printf("wrap square: max |Δ| %.2e (exact tanh)%n", worst);
            assertClose(expected, actual, 2e-4, 1e-4);
            // 7x5 pixels: 19x14 cells, 266 patches, padded into vision_288
            Media.Image wide = Gemma4VisionHloTest.image(random, 7, 5);
            assertEquals(266, java.positions(wide));
            assertClose(
                    Gemma4VisionHloTest.project(java, wide),
                    Gemma4VisionHloTest.project(images, wide),
                    2e-4,
                    1e-4);
            // 5x9 pixels: 12x22 cells exceed the 20-row table (both towers refuse it)
            Media.Image tall = Gemma4VisionHloTest.image(random, 5, 9);
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Gemma4VisionHloTest.project(images, tall));
        }
    }

    /** The {@code gemma4uv} projector: 6-pixel patches (2 · merge 3), a 20-row table. */
    static final Gemma4UnifiedVisionHloExporter.Config UNIFIED =
            new Gemma4UnifiedVisionHloExporter.Config(6, 16, 12, 20, 1e-6f);

    @Test
    void wrapsTheUnifiedProjector(@TempDir Path dir) throws IOException {
        Path mmproj = dir.resolve("mmproj-gemma4uv.gguf");
        writeUnified(mmproj);
        try (Arena arena = Arena.ofShared()) {
            Gemma4VisionUnified java = Gemma4VisionUnified.loadModel(mmproj, arena);
            Multimodal port =
                    new Multimodal() {
                        @Override
                        @SuppressWarnings("unchecked")
                        public <R extends Media> Optional<MediaProjector<R>> projector(
                                Class<R> modality) {
                            return modality == Media.Image.class
                                    ? Optional.of((MediaProjector<R>) java)
                                    : Optional.empty();
                        }
                    };
            Multimodal wrapped =
                    HloVision.wrap(
                            port,
                            mmproj,
                            "interpreter",
                            new int[] {256, 288},
                            FloatType.F32,
                            arena);
            MediaProjector<Media.Image> images = wrapped.projector(Media.Image.class).orElseThrow();
            assertInstanceOf(HloGemma4Vision.class, images);
            Random random = new Random(7);
            // 5x5 pixels: 16x16 patches at 280 tokens (vision_256); 7x5: 19x14, into vision_288
            for (Media.Image image :
                    List.of(
                            Gemma4VisionHloTest.image(random, 5, 5),
                            Gemma4VisionHloTest.image(random, 7, 5))) {
                assertEquals(java.planId(), images.planId());
                float[] expected = Gemma4VisionHloTest.project(java, image);
                float[] actual = Gemma4VisionHloTest.project(images, image);
                assertEquals(java.positions(image) * UNIFIED.modelDim(), actual.length);
                assertClose(expected, actual, 1e-5, 1e-5);
            }
            // 5x9 pixels: 12x22 patches exceed the 20-row table
            Media.Image tall = Gemma4VisionHloTest.image(random, 5, 9);
            assertThrows(
                    IllegalArgumentException.class,
                    () -> Gemma4VisionHloTest.project(images, tall));
        }
    }

    /** A {@code gemma4uv} mmproj with random F32 tensors, the patch kernel 4-D. */
    static void writeUnified(Path file) throws IOException {
        Gemma4UnifiedVisionHloExporter.Config c = UNIFIED;
        List<Slot> slots = Gemma4UnifiedVisionHloExporter.weights(c, name -> Quant.Format.F32);
        Map<String, float[]> floats = RandomWeights.of(slots, new Random(13));
        Map<String, long[]> shapes = new LinkedHashMap<>();
        for (Slot s : slots) {
            shapes.put(s.name(), s.type().dims());
        }
        shapes.put(
                "v.patch_embd.weight", new long[] {c.visionDim(), 3, c.patchSize(), c.patchSize()});
        write(
                file,
                Builder.newBuilder()
                        .putString("general.architecture", "clip")
                        .putString("clip.vision.projector_type", "gemma4uv")
                        .putUnsignedInteger("clip.vision.patch_size", 2)
                        .putUnsignedInteger("clip.vision.proj_scale_factor", 3)
                        .putUnsignedInteger("clip.vision.embedding_length", c.visionDim())
                        .putUnsignedInteger("clip.vision.projection_dim", c.modelDim())
                        .putFloat("clip.vision.attention.layer_norm_epsilon", c.rmsEps()),
                shapes,
                floats);
    }

    /** A {@code gemma4v} mmproj with random F32 tensors, the patch kernel 4-D. */
    static void write(Path file) throws IOException {
        Config c = CONFIG;
        List<Slot> slots = Gemma4VisionHloExporter.weights(c, name -> Quant.Format.F32);
        Map<String, float[]> floats = RandomWeights.of(slots, new Random(11));
        CLAMPS.forEach((name, value) -> floats.put(name, new float[] {value}));
        Map<String, long[]> shapes = new LinkedHashMap<>();
        for (Slot s : slots) {
            shapes.put(s.name(), s.type().dims());
        }
        shapes.put(
                "v.patch_embd.weight", new long[] {c.visionDim(), 3, c.patchSize(), c.patchSize()});
        Builder b =
                Builder.newBuilder()
                        .putString("general.architecture", "clip")
                        .putString("clip.vision.projector_type", "gemma4v")
                        .putUnsignedInteger("clip.vision.patch_size", c.patchSize())
                        .putUnsignedInteger("clip.vision.embedding_length", c.visionDim())
                        .putUnsignedInteger("clip.vision.attention.head_count", c.headCount())
                        .putUnsignedInteger("clip.vision.block_count", c.layerCount())
                        .putUnsignedInteger("clip.vision.feed_forward_length", c.ffnDim())
                        .putUnsignedInteger("clip.vision.projection_dim", c.modelDim())
                        .putUnsignedInteger("clip.vision.proj_scale_factor", c.merge())
                        .putFloat("clip.vision.attention.layer_norm_epsilon", c.normEps());
        write(file, b, shapes, floats);
    }

    /**
     * {@code b}'s metadata and the F32 tensors {@code floats} of {@code shapes} to {@code file}.
     */
    static void write(Path file, Builder b, Map<String, long[]> shapes, Map<String, float[]> floats)
            throws IOException {
        long offset = 0;
        for (var e : shapes.entrySet()) {
            long[] dims = e.getValue();
            long[] gguf = new long[dims.length];
            for (int i = 0; i < dims.length; i++) {
                gguf[i] = dims[dims.length - 1 - i];
            }
            b.putTensor(TensorEntry.create(e.getKey(), gguf, GGMLType.F32, offset));
            long bytes = (long) floats.get(e.getKey()).length * Float.BYTES;
            offset += (bytes + 31) / 32 * 32;
        }
        GGUF gguf = b.build();
        GGUF.write(gguf, file);
        try (FileChannel out = FileChannel.open(file, StandardOpenOption.WRITE)) {
            long base = GGUF.read(file).getTensorDataOffset();
            for (TensorEntry t : gguf.getTensors()) {
                float[] values = floats.get(t.name());
                ByteBuffer bytes =
                        ByteBuffer.allocate(values.length * Float.BYTES)
                                .order(ByteOrder.LITTLE_ENDIAN);
                bytes.asFloatBuffer().put(values);
                long at = base + t.offset();
                while (bytes.hasRemaining()) {
                    at += out.write(bytes, at);
                }
            }
        }
    }
}
