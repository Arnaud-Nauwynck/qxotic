package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4UnifiedVisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionInputs;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.Objects;
import java.util.function.Consumer;

/**
 * A Gemma 4 image projector whose {@code gemma4v} tower runs as a StableHLO program ({@link
 * Gemma4VisionHloExporter}) instead of on the CPU kernels. The Java port's projector stays the
 * reference for the geometry ({@link #positions}, {@link #planId}); this class sizes the image at
 * the still-image token budget ({@code jinfer.gemma4.imageTokenBudget}, {@link
 * Gemma4VisionInputs#imageBudget}), checks that it gives the port's row count, builds the program's
 * inputs and calls the smallest {@code vision_N} entry holding its patches. An image's rows are one
 * bidirectional block, so they are delivered in one chunk, as the Java tower does.
 *
 * <p>The {@code gemma4uv} unified projector ({@link Gemma4UnifiedVisionHloExporter}) is served the
 * same way: raster patches (a merge of 1), no {@code count} argument.
 */
public final class HloGemma4Vision implements MediaProjector<Media.Image> {

    private final MediaProjector<Media.Image> geometry;
    private final HloRunner runner;
    private final int patchSize, merge, positionSize, modelDim;
    private final boolean withCount;
    private final int budget;

    /**
     * {@code geometry}: the Java port's image projector of the same mmproj; {@code runner}: the
     * vision program with its weights bound; {@code budget}: tokens per image.
     */
    public HloGemma4Vision(
            MediaProjector<Media.Image> geometry,
            HloRunner runner,
            Gemma4VisionHloExporter.Config config,
            int budget) {
        this(
                geometry,
                runner,
                config.patchSize(),
                config.merge(),
                config.positionSize(),
                config.modelDim(),
                true,
                budget);
    }

    /** The {@code gemma4uv} projector's program, at {@code budget} tokens per image. */
    public HloGemma4Vision(
            MediaProjector<Media.Image> geometry,
            HloRunner runner,
            Gemma4UnifiedVisionHloExporter.Config config,
            int budget) {
        this(
                geometry,
                runner,
                config.patchSize(),
                1,
                config.positionSize(),
                config.modelDim(),
                false,
                budget);
    }

    /** The {@code gemma4uv} projector's program at the still-image budget. */
    public HloGemma4Vision(
            MediaProjector<Media.Image> geometry,
            HloRunner runner,
            Gemma4UnifiedVisionHloExporter.Config config) {
        this(geometry, runner, config, Gemma4VisionInputs.imageBudget());
    }

    private HloGemma4Vision(
            MediaProjector<Media.Image> geometry,
            HloRunner runner,
            int patchSize,
            int merge,
            int positionSize,
            int modelDim,
            boolean withCount,
            int budget) {
        this.geometry = Objects.requireNonNull(geometry, "geometry");
        this.runner = Objects.requireNonNull(runner, "runner");
        this.patchSize = patchSize;
        this.merge = merge;
        this.positionSize = positionSize;
        this.modelDim = modelDim;
        this.withCount = withCount;
        if (budget <= 0) {
            throw new IllegalArgumentException("budget must be positive");
        }
        this.budget = budget;
        if (runner.manifest().entries(EntryPoint.Kind.VISION).isEmpty()) {
            throw new IllegalArgumentException("the program has no vision entries");
        }
    }

    /** At the still-image budget the Java port uses. */
    public HloGemma4Vision(
            MediaProjector<Media.Image> geometry,
            HloRunner runner,
            Gemma4VisionHloExporter.Config config) {
        this(geometry, runner, config, Gemma4VisionInputs.imageBudget());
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
        int count = positions(image);
        if (count > maxChunkSize) {
            throw new IllegalArgumentException(
                    "vision block has "
                            + count
                            + " projected rows, exceeding maxChunkSize "
                            + maxChunkSize);
        }
        float[] rows = encode(image);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment data = arena.allocate((long) rows.length * Float.BYTES, 64);
            MemorySegment.copy(rows, 0, data, ValueLayout.JAVA_FLOAT_UNALIGNED, 0, rows.length);
            sink.accept(Views.wrap(data, DataType.FP32, Shape.flat(count, modelDim)));
        }
    }

    /** The image's decoder rows, {@code [positions(image), modelDim]} row-major. */
    public float[] encode(Media.Image image) {
        Gemma4VisionInputs inputs =
                Gemma4VisionInputs.of(patchSize, merge, positionSize, image, budget);
        int expected = geometry.positions(image);
        if (inputs.rows() != expected) {
            throw new IllegalStateException(
                    "image sized to "
                            + inputs.rows()
                            + " rows at budget "
                            + budget
                            + ", the port's projector gives "
                            + expected);
        }
        EntryPoint entry = runner.visionEntry(inputs.patches());
        if (entry == null) {
            throw new IllegalStateException(
                    "an image of "
                            + inputs.patches()
                            + " patches is larger than the vision program's entries (up to "
                            + maxPatches()
                            + "): lower jinfer.gemma4.imageTokenBudget or export larger entries");
        }
        float[] out;
        try (Arena arena = Arena.ofConfined()) {
            out = runner.encode(entry, inputs.arguments(arena, entry.rows(), withCount));
        }
        return Arrays.copyOf(out, inputs.rows() * modelDim);
    }
}
