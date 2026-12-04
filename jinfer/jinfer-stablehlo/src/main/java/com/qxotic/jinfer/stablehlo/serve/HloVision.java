package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4UnifiedVisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35VisionHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

/**
 * The vision tower of a media companion as a StableHLO program ({@code jinfer.hlo.vision}): a
 * {@link Multimodal} that answers images with the program ({@link HloQwen35Vision} for a {@code
 * qwen3vl_merger} mmproj, {@link HloGemma4Vision} for {@code gemma4v} and {@code gemma4uv}) and
 * every other modality with the Java port's projectors.
 */
public final class HloVision {

    private HloVision() {}

    /**
     * The vision program of an mmproj: its projector type ({@code clip.vision.projector_type}), the
     * program, the exporter's {@code Config} ({@link Qwen35VisionHloExporter.Config}, {@link
     * Gemma4VisionHloExporter.Config} or {@link Gemma4UnifiedVisionHloExporter.Config}) and the
     * package key ({@link HloPackages#visionKey}).
     */
    public record Exported(String projectorType, ExportedModel model, Object config, String key) {}

    /**
     * Exports the vision tower of the mmproj {@code mmproj} with {@code patchCounts} entries and
     * weights as {@code weightType}; its tensors are mapped for {@code arena}'s lifetime.
     */
    public static Exported export(
            Path mmproj, int[] patchCounts, ElementType weightType, Arena arena)
            throws IOException {
        GGUF gguf;
        Map<String, MemoryView<MemorySegment>> tensors;
        try (FileChannel channel = FileChannel.open(mmproj, StandardOpenOption.READ)) {
            gguf = ModelLoader.readGguf(channel, mmproj.toString());
            tensors = new HashMap<>(ModelLoader.loadTensors(channel, gguf, arena));
        }
        return export(gguf, tensors, mmproj, patchCounts, weightType);
    }

    /**
     * Exports the vision tower of the mmproj {@code gguf} ({@code tensors}: its tensors, mutable:
     * the patch kernels, stored 4-D, are re-viewed as the {@code [out, in]} matrices the program
     * reads).
     *
     * @throws UnsupportedOperationException for a projector type without exporter
     */
    static Exported export(
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            Path mmproj,
            int[] patchCounts,
            ElementType weightType) {
        String type = projectorType(gguf);
        String key = HloPackages.visionKey(gguf, tensors, patchCounts, weightType);
        return switch (type) {
            case Gemma4VisionHloExporter.ARCHITECTURE -> {
                Gemma4VisionHloExporter.Config config =
                        Gemma4VisionHloExporter.Config.of(
                                gguf, positionColumns(tensors, mmproj), tensors.keySet());
                flatten(
                        tensors,
                        mmproj,
                        "v.patch_embd.weight",
                        config.visionDim(),
                        config.patchVector());
                yield new Exported(
                        type,
                        Gemma4VisionHloExporter.export(
                                config,
                                new Gemma4VisionHloExporter.Options(
                                        patchCounts, weightType, false)),
                        config,
                        key);
            }
            case Gemma4UnifiedVisionHloExporter.ARCHITECTURE -> {
                Gemma4UnifiedVisionHloExporter.Config config =
                        Gemma4UnifiedVisionHloExporter.Config.of(
                                gguf, positionColumns(tensors, mmproj));
                flatten(
                        tensors,
                        mmproj,
                        "v.patch_embd.weight",
                        config.visionDim(),
                        config.patchVector());
                yield new Exported(
                        type,
                        Gemma4UnifiedVisionHloExporter.export(
                                config,
                                new Gemma4UnifiedVisionHloExporter.Options(
                                        patchCounts, weightType)),
                        config,
                        key);
            }
            case Qwen35VisionHloExporter.ARCHITECTURE -> {
                Qwen35VisionHloExporter.Config config =
                        Qwen35VisionHloExporter.Config.of(
                                gguf,
                                rows(tensors, "v.position_embd.weight"),
                                rows(tensors, "mm.0.weight"));
                // the patch kernels are stored 4-D [out, channel, ky, kx]: the program reads
                // [out, in]
                for (String name : new String[] {"v.patch_embd.weight", "v.patch_embd.weight.1"}) {
                    flatten(tensors, mmproj, name, config.visionDim(), config.patchVector());
                }
                yield new Exported(
                        type,
                        Qwen35VisionHloExporter.export(
                                config,
                                new Qwen35VisionHloExporter.Options(patchCounts, weightType)),
                        config,
                        key);
            }
            default ->
                    throw new UnsupportedOperationException(
                            "vision projector '"
                                    + type
                                    + "' is not exported (qwen3vl_merger, gemma4v, gemma4uv)");
        };
    }

    /** {@code clip.vision.projector_type}, else {@code clip.projector_type}, else empty. */
    static String projectorType(GGUF gguf) {
        return gguf.getStringOrDefault(
                "clip.vision.projector_type", gguf.getStringOrDefault("clip.projector_type", ""));
    }

    /**
     * {@code java} (the port's projectors of {@code mmproj}) with its image projector replaced by
     * the program: the mmproj exported with {@code patchCounts} entries, run on {@code backend},
     * weights as {@code weightType} ({@code f32}, {@code f16} or {@code bf16}); the runner closes
     * with {@code arena}.
     */
    public static Multimodal wrap(
            Multimodal java,
            Path mmproj,
            String backend,
            int[] patchCounts,
            ElementType weightType,
            Arena arena)
            throws IOException {
        MediaProjector<Media.Image> geometry =
                java.projector(Media.Image.class)
                        .orElseThrow(
                                () ->
                                        new IllegalArgumentException(
                                                "the model has no image projector"));
        GGUF gguf;
        Map<String, MemoryView<MemorySegment>> tensors;
        try (FileChannel channel = FileChannel.open(mmproj, StandardOpenOption.READ)) {
            gguf = ModelLoader.readGguf(channel, mmproj.toString());
            tensors = new HashMap<>(ModelLoader.loadTensors(channel, gguf, arena));
        }
        Exported e;
        try {
            e = export(gguf, tensors, mmproj, patchCounts, weightType);
        } catch (UnsupportedOperationException unsupported) {
            throw new UnsupportedOperationException(
                    "jinfer.hlo.vision: " + unsupported.getMessage(), unsupported);
        }
        HloRunner runner = open(e.model(), tensors, backend, arena);
        MediaProjector<Media.Image> images = projector(geometry, runner, gguf, e.config());
        return new Multimodal() {
            @Override
            @SuppressWarnings("unchecked")
            public <R extends Media> Optional<MediaProjector<R>> projector(Class<R> modality) {
                return modality == Media.Image.class
                        ? Optional.of((MediaProjector<R>) images)
                        : java.projector(modality);
            }

            @Override
            public boolean supports(Class<? extends Media> modality) {
                return java.supports(modality);
            }
        };
    }

    /**
     * The image projector that runs the vision program {@code runner} (weights bound) of an
     * exporter {@code config} ({@link Exported#config}); {@code geometry}: the Java port's
     * projector of the same mmproj {@code gguf} (image geometry and plan id).
     */
    static MediaProjector<Media.Image> projector(
            MediaProjector<Media.Image> geometry, HloRunner runner, GGUF gguf, Object config) {
        return switch (config) {
            case Qwen35VisionHloExporter.Config c ->
                    new HloQwen35Vision(
                            geometry,
                            runner,
                            c,
                            gguf.getValueOrDefault(
                                    float[].class,
                                    "clip.vision.image_mean",
                                    new float[] {0.5f, 0.5f, 0.5f}),
                            gguf.getValueOrDefault(
                                    float[].class,
                                    "clip.vision.image_std",
                                    new float[] {0.5f, 0.5f, 0.5f}));
            case Gemma4VisionHloExporter.Config c -> new HloGemma4Vision(geometry, runner, c);
            case Gemma4UnifiedVisionHloExporter.Config c ->
                    new HloGemma4Vision(geometry, runner, c);
            default -> throw new IllegalStateException("config " + config);
        };
    }

    /** Columns of {@code v.position_embd.weight} (Gemma 4's position table). */
    private static int positionColumns(
            Map<String, MemoryView<MemorySegment>> tensors, Path mmproj) {
        MemoryView<MemorySegment> table = tensors.get("v.position_embd.weight");
        if (table == null) {
            throw new IllegalArgumentException(
                    mmproj.getFileName() + ": no v.position_embd.weight");
        }
        return Math.toIntExact(table.dataType().logicalShape(table.shape()).flatAt(1));
    }

    /** {@code name} re-viewed as {@code [rows, columns]} (a conv kernel stored 4-D). */
    private static void flatten(
            Map<String, MemoryView<MemorySegment>> tensors,
            Path mmproj,
            String name,
            int rows,
            int columns) {
        MemoryView<MemorySegment> v = tensors.get(name);
        if (v == null) {
            throw new IllegalArgumentException(mmproj.getFileName() + ": no " + name);
        }
        tensors.put(name, v.view(Shape.flat(rows, columns)));
    }

    /** The program on {@code backend} with {@code tensors} bound, closed with {@code arena}. */
    static HloRunner open(
            ExportedModel exported,
            Map<String, MemoryView<MemorySegment>> tensors,
            String backend,
            Arena arena) {
        HloRunner runner = HloModelProvider.open(backend, exported, null);
        try {
            runner.bindWeights(GgufWeights.of(tensors, Map.of()));
            MemorySegment.NULL.reinterpret(arena, s -> runner.close());
        } catch (RuntimeException | Error failure) {
            runner.close();
            throw failure;
        }
        return runner;
    }

    /** {@code f32}, {@code f16} or {@code bf16}. */
    public static ElementType weightType(String s) {
        return switch (s.trim().toLowerCase(java.util.Locale.ROOT)) {
            case "f32" -> FloatType.F32;
            case "f16" -> FloatType.F16;
            case "bf16" -> FloatType.BF16;
            default ->
                    throw new IllegalArgumentException("vision weights " + s + ": f32, f16, bf16");
        };
    }

    private static int rows(Map<String, MemoryView<MemorySegment>> tensors, String name) {
        MemoryView<MemorySegment> v = tensors.get(name);
        if (v == null) {
            throw new IllegalArgumentException("mmproj tensor missing: " + name);
        }
        return Math.toIntExact(v.dataType().logicalShape(v.shape()).flatAt(0));
    }
}
