package com.qxotic.jinfer.stablehlo.models.gemma4;

import com.qxotic.jinfer.kernels.Resample;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.stablehlo.runtime.HostArgument;
import com.qxotic.jinfer.stablehlo.runtime.HostData;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.util.Arrays;
import java.util.List;

/**
 * The host half of the Gemma 4 vision program ({@link Gemma4VisionHloExporter}): an image sized to
 * a token budget ({@code VisionPreprocess.targetSize}), resized with Pillow's bicubic on 8-bit RGB
 * ({@code VisionPreprocess.toCHW}), as im2col rows scaled to {@code [−1, 1]} ({@code
 * VisionPreprocess.im2col}) in merge-block-major order, with each patch's (x, y) coordinates.
 * {@code VisionPreprocess} is package-private in {@code jinfer-gemma4}; this mirrors it.
 *
 * @param patches real patches ({@code patchesX · patchesY})
 * @param rows pooled rows ({@code patches / merge²}), the decoder positions of the image
 */
public record Gemma4VisionInputs(int patches, int rows, float[] im2col, int[] coords) {

    /**
     * {@code VisionPreprocess.IMAGE_TOKEN_BUDGET}: {@code jinfer.gemma4.imageTokenBudget}
     * (70|140|280|560|1120), default 280.
     */
    public static int imageBudget() {
        String value = System.getProperty("jinfer.gemma4.imageTokenBudget");
        if (value == null) {
            return 280;
        }
        int budget = Integer.parseInt(value.trim());
        if (budget != 70 && budget != 140 && budget != 280 && budget != 560 && budget != 1120) {
            throw new IllegalArgumentException(
                    "jinfer.gemma4.imageTokenBudget must be 70|140|280|560|1120, got " + budget);
        }
        return budget;
    }

    /**
     * {@code VisionPreprocess.targetSize}: the largest {@code [width, height]} with the image's
     * aspect, both multiples of {@code side}, at most {@code maxTokens} cells.
     */
    public static int[] targetSize(int width, int height, int side, int maxTokens) {
        if (width <= 0 || height <= 0 || side <= 0 || maxTokens <= 0) {
            throw new IllegalArgumentException("invalid image geometry");
        }
        double factor = Math.sqrt((double) maxTokens * side * side / ((double) height * width));
        int targetHeight = (int) Math.floor(factor * height / side) * side;
        int targetWidth = (int) Math.floor(factor * width / side) * side;
        int maxSide = maxTokens * side;
        if (targetHeight == 0) {
            targetHeight = side;
            targetWidth = Math.min(Math.max(1, width / height) * side, maxSide);
        } else if (targetWidth == 0) {
            targetWidth = side;
            targetHeight = Math.min(Math.max(1, height / width) * side, maxSide);
        }
        return new int[] {targetWidth, targetHeight};
    }

    /** The inputs of {@code image} sized at {@code budget} tokens. */
    public static Gemma4VisionInputs of(
            Gemma4VisionHloExporter.Config c, Media.Image image, int budget) {
        return of(c.patchSize(), c.merge(), c.positionSize(), image, budget);
    }

    /** The inputs of {@code image} for the {@code gemma4uv} projector: raster patches. */
    public static Gemma4VisionInputs of(
            Gemma4UnifiedVisionHloExporter.Config c, Media.Image image, int budget) {
        return of(c.patchSize(), 1, c.positionSize(), image, budget);
    }

    /**
     * The inputs of {@code image} sized at {@code budget} cells of {@code merge × merge} patches of
     * {@code patchSize} pixels, for a position table of {@code positionSize} rows per axis.
     */
    public static Gemma4VisionInputs of(
            int patchSize, int merge, int positionSize, Media.Image image, int budget) {
        int[] size = targetSize(image.width(), image.height(), patchSize * merge, budget);
        int width = size[0], height = size[1];
        int[] rgb = Resample.bicubic(image, width, height, false);
        int plane = width * height;
        float[] chw = new float[3 * plane];
        for (int ch = 0; ch < 3; ch++) {
            for (int i = 0; i < plane; i++) {
                chw[ch * plane + i] = rgb[i * 3 + ch] / 255.0f;
            }
        }
        return of(patchSize, merge, positionSize, chw, width, height);
    }

    /**
     * The inputs of a {@code width × height} image (multiples of {@code patchSize · merge}) whose
     * pixels are {@code chw}: CHW planes in {@code [0, 1]}.
     */
    public static Gemma4VisionInputs of(
            Gemma4VisionHloExporter.Config c, float[] chw, int width, int height) {
        return of(c.patchSize(), c.merge(), c.positionSize(), chw, width, height);
    }

    /**
     * The inputs of a {@code width × height} image (multiples of {@code patchSize · merge}),
     * patches in merge-block-major order (raster for a merge of 1).
     */
    public static Gemma4VisionInputs of(
            int patchSize, int merge, int positionSize, float[] chw, int width, int height) {
        int p = patchSize, m = merge, side = p * m;
        if (width <= 0 || height <= 0 || width % side != 0 || height % side != 0) {
            throw new IllegalArgumentException(
                    width + "×" + height + " is not a grid of " + side + "-pixel cells");
        }
        int plane = Math.multiplyExact(width, height);
        if (chw.length != Math.multiplyExact(3, plane)) {
            throw new IllegalArgumentException(chw.length + " pixels for 3×" + plane);
        }
        int px = width / p, py = height / p;
        if (px > positionSize || py > positionSize) {
            throw new IllegalArgumentException(
                    "patch grid " + px + "x" + py + " exceeds position table " + positionSize);
        }
        int n = px * py, pp = p * p, vec = 3 * pp, outX = px / m;
        float[] im2col = new float[Math.multiplyExact(n, vec)];
        int[] coords = new int[2 * n];
        for (int t = 0; t < n; t++) {
            int cellIndex = t / (m * m), inCell = t % (m * m);
            int x = (cellIndex % outX) * m + inCell % m;
            int y = (cellIndex / outX) * m + inCell / m;
            coords[2 * t] = x;
            coords[2 * t + 1] = y;
            int base = y * p * width + x * p;
            for (int ky = 0; ky < p; ky++) {
                for (int kx = 0; kx < p; kx++) {
                    int src = base + ky * width + kx, dst = t * vec + ky * p + kx;
                    for (int ch = 0; ch < 3; ch++) {
                        im2col[dst + ch * pp] = chw[ch * plane + src] * 2f - 1f;
                    }
                }
            }
        }
        return new Gemma4VisionInputs(n, n / (m * m), im2col, coords);
    }

    /**
     * The arguments of a {@code vision_entryPatches} entry: these inputs padded to {@code
     * entryPatches} (zero pixels, coordinates 0).
     */
    public List<HostArgument> arguments(Arena arena, int entryPatches) {
        return arguments(arena, entryPatches, true);
    }

    /**
     * The arguments of a {@code vision_entryPatches} entry, the {@code count} scalar only when
     * {@code withCount} (the {@code gemma4uv} program has none).
     */
    public List<HostArgument> arguments(Arena arena, int entryPatches, boolean withCount) {
        if (entryPatches < patches) {
            throw new IllegalArgumentException(patches + " patches in an entry of " + entryPatches);
        }
        int vec = im2col.length / patches;
        HostArgument pixels =
                new HostArgument(
                        TensorType.of(FloatType.F32, entryPatches, vec),
                        HostData.fromFloats(
                                arena, FloatType.F32, Arrays.copyOf(im2col, entryPatches * vec)));
        HostArgument grid =
                HostArgument.i32(arena, Arrays.copyOf(coords, 2 * entryPatches), entryPatches, 2);
        return withCount
                ? List.of(pixels, grid, HostArgument.scalar(arena, patches))
                : List.of(pixels, grid);
    }
}
