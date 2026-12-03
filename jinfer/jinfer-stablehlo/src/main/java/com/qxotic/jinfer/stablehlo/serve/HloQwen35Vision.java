package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35VisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35VisionInputs;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Objects;
import java.util.function.Consumer;

/**
 * A Qwen3.5 image projector whose tower runs as a StableHLO program ({@link
 * Qwen35VisionHloExporter}) instead of on the CPU kernels: the Java port's projector still decides
 * the geometry ({@link #positions}, {@link #decoderPositions}: smart resize, merged grid) and is
 * the reference; this class resizes and normalizes the image, builds the program's inputs ({@link
 * Qwen35VisionInputs}) and calls the smallest {@code vision_N} entry holding its patches.
 */
public final class HloQwen35Vision implements MediaProjector<Media.Image> {

    private final MediaProjector<Media.Image> geometry;
    private final HloRunner runner;
    private final Qwen35VisionHloExporter.Config config;
    private final float[] mean, std;

    /**
     * {@code geometry}: the Java port's projector of the same mmproj; {@code runner}: the vision
     * program with its weights bound; {@code mean} / {@code std}: the mmproj's {@code
     * clip.vision.image_mean / image_std}.
     */
    public HloQwen35Vision(
            MediaProjector<Media.Image> geometry,
            HloRunner runner,
            Qwen35VisionHloExporter.Config config,
            float[] mean,
            float[] std) {
        this.geometry = Objects.requireNonNull(geometry, "geometry");
        this.runner = Objects.requireNonNull(runner, "runner");
        this.config = Objects.requireNonNull(config, "config");
        if (mean.length != 3 || std.length != 3) {
            throw new IllegalArgumentException("image mean / std need three channels");
        }
        this.mean = mean.clone();
        this.std = std.clone();
        if (runner.manifest().entries(EntryPoint.Kind.VISION).isEmpty()) {
            throw new IllegalArgumentException("the program has no vision entries");
        }
    }

    @Override
    public int positions(Media.Image image) {
        return geometry.positions(image);
    }

    @Override
    public Batch.Positions decoderPositions(Media.Image image) {
        return geometry.decoderPositions(image);
    }

    /** The Java projector's plan: the rows match it up to the backend's rounding. */
    @Override
    public String planId() {
        return geometry.planId();
    }

    /** The largest image the program encodes, in patches. */
    public int maxPatches() {
        return runner.manifest().entries(EntryPoint.Kind.VISION).stream()
                .mapToInt(EntryPoint::rows)
                .max()
                .orElse(0);
    }

    @Override
    public void project(Media.Image image, int maxChunkSize, Consumer<MemoryView<?>> sink) {
        Objects.requireNonNull(sink, "sink");
        if (maxChunkSize <= 0) {
            throw new IllegalArgumentException("maxChunkSize must be positive");
        }
        float[] rows = encode(image);
        int width = config.modelDim(), count = rows.length / width;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment data = arena.allocate((long) rows.length * Float.BYTES, 64);
            MemorySegment.copy(
                    rows,
                    0,
                    data,
                    java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED,
                    0,
                    rows.length);
            MemoryView<MemorySegment> all =
                    Views.wrap(
                            data,
                            com.qxotic.jota.DataType.FP32,
                            com.qxotic.jota.Shape.flat(count, width));
            for (int from = 0; from < count; from += maxChunkSize) {
                sink.accept(all.slice(0, from, Math.min(count, from + maxChunkSize)));
            }
        }
    }

    /** The image's decoder rows, {@code [positions(image), modelDim]} row-major. */
    public float[] encode(Media.Image image) {
        Batch.Positions grid = geometry.decoderPositions(image);
        int cells = grid.count();
        int gridW = grid.value(cells - 1, 2) + 1, gridH = grid.value(cells - 1, 1) + 1;
        int cell = 2 * config.patchSize();
        int width = gridW * cell, height = gridH * cell;
        Qwen35VisionInputs inputs =
                Qwen35VisionInputs.of(
                        config,
                        Qwen35VisionInputs.normalize(image, width, height, mean, std),
                        width,
                        height);
        EntryPoint entry = runner.visionEntry(inputs.patches());
        if (entry == null) {
            throw new IllegalStateException(
                    "an image of "
                            + inputs.patches()
                            + " patches is larger than the vision program's entries (up to "
                            + maxPatches()
                            + "): lower jinfer.qwen35.imageMaxTokens or export larger entries");
        }
        float[] out;
        try (Arena arena = Arena.ofConfined()) {
            out = runner.encode(entry, inputs.arguments(arena, entry.rows()));
        }
        return java.util.Arrays.copyOf(out, cells * config.modelDim());
    }
}
