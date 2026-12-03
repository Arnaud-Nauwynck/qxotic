package com.qxotic.jinfer.stablehlo.models.qwen35;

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
 * The host half of the vision program ({@link Qwen35VisionHloExporter}): an image's normalized
 * pixels as im2col rows in the tower's 2×2-block-major order, each patch's (y, x) coordinates, and
 * the bilinear blend of the position table ({@code Qwen35Vision.resizePositions}: align-corners,
 * the table itself at the native grid) as four row indices and weights per patch.
 *
 * @param patches real patches ({@code patchesX · patchesY})
 */
public record Qwen35VisionInputs(
        int patches, float[] im2col, int[] posIndex, float[] posWeight, int[] coords) {

    /**
     * The inputs of a {@code width × height} image (multiples of {@code 2 · patchSize}) whose
     * pixels are {@code pixels}: normalized, CHW planes ({@code Qwen35VisionPreprocess.normalize}).
     */
    public static Qwen35VisionInputs of(
            Qwen35VisionHloExporter.Config c, float[] pixels, int width, int height) {
        int p = c.patchSize();
        if (width <= 0 || height <= 0 || width % (2 * p) != 0 || height % (2 * p) != 0) {
            throw new IllegalArgumentException(
                    width + "×" + height + " is not a grid of " + (2 * p) + "-pixel cells");
        }
        int plane = Math.multiplyExact(width, height);
        if (pixels.length != Math.multiplyExact(3, plane)) {
            throw new IllegalArgumentException(pixels.length + " pixels for 3×" + plane);
        }
        int px = width / p, py = height / p, n = px * py, pp = p * p, vec = c.patchVector();
        float[] im2col = new float[Math.multiplyExact(n, vec)];
        int[] coords = new int[2 * n];
        int[] index = new int[4 * n];
        float[] weight = new float[4 * n];
        int side = c.positionSide();
        boolean nativeGrid = px == side && py == side;
        for (int t = 0; t < n; t++) {
            int y = tokenY(t, px), x = tokenX(t, px);
            coords[2 * t] = y;
            coords[2 * t + 1] = x;
            int base = y * p * width + x * p;
            for (int ky = 0; ky < p; ky++) {
                for (int kx = 0; kx < p; kx++) {
                    int src = base + ky * width + kx, dst = t * vec + ky * p + kx;
                    im2col[dst] = pixels[src];
                    im2col[dst + pp] = pixels[plane + src];
                    im2col[dst + 2 * pp] = pixels[2 * plane + src];
                }
            }
            if (nativeGrid) {
                index[4 * t] = y * side + x;
                weight[4 * t] = 1f;
                continue;
            }
            float gy = y * (side - 1.0f) / Math.max(1, py - 1);
            int y0 = (int) gy, y1 = Math.min(side - 1, y0 + 1);
            float wy = gy - y0;
            float gx = x * (side - 1.0f) / Math.max(1, px - 1);
            int x0 = (int) gx, x1 = Math.min(side - 1, x0 + 1);
            float wx = gx - x0;
            index[4 * t] = y0 * side + x0;
            index[4 * t + 1] = y0 * side + x1;
            index[4 * t + 2] = y1 * side + x0;
            index[4 * t + 3] = y1 * side + x1;
            weight[4 * t] = (1 - wx) * (1 - wy);
            weight[4 * t + 1] = wx * (1 - wy);
            weight[4 * t + 2] = (1 - wx) * wy;
            weight[4 * t + 3] = wx * wy;
        }
        return new Qwen35VisionInputs(n, im2col, index, weight, coords);
    }

    /**
     * {@code Qwen35VisionPreprocess.normalize}: the image stretched (Pillow bicubic on 8-bit RGB)
     * to {@code width × height}, then {@code (v / 255 − mean) / std} per channel, CHW planes.
     */
    public static float[] normalize(
            Media.Image image, int width, int height, float[] mean, float[] std) {
        int plane = Math.multiplyExact(width, height);
        int[] rgb = Resample.bicubic(image, width, height, false);
        float[] out = new float[Math.multiplyExact(3, plane)];
        for (int ch = 0; ch < 3; ch++) {
            for (int i = 0; i < plane; i++) {
                out[ch * plane + i] = (rgb[i * 3 + ch] / 255f - mean[ch]) / std[ch];
            }
        }
        return out;
    }

    /**
     * The arguments of a {@code vision_rows} entry: these inputs, padded to {@code rows} patches
     * (zero pixels, position row 0 with weight 0, coordinates 0).
     */
    public List<HostArgument> arguments(Arena arena, int rows) {
        if (rows < patches || rows % 4 != 0) {
            throw new IllegalArgumentException(patches + " patches in an entry of " + rows);
        }
        int vec = im2col.length / patches;
        return List.of(
                new HostArgument(
                        TensorType.of(FloatType.F32, rows, vec),
                        HostData.fromFloats(
                                arena, FloatType.F32, Arrays.copyOf(im2col, rows * vec))),
                HostArgument.i32(arena, Arrays.copyOf(posIndex, 4 * rows), rows, 4),
                new HostArgument(
                        TensorType.of(FloatType.F32, rows, 4),
                        HostData.fromFloats(
                                arena, FloatType.F32, Arrays.copyOf(posWeight, 4 * rows))),
                HostArgument.i32(arena, Arrays.copyOf(coords, 2 * rows), rows, 2),
                HostArgument.scalar(arena, patches));
    }

    /** Row {@code y} of token {@code t} in 2×2-block-major order ({@code Qwen35Vision.tokenY}). */
    static int tokenY(int t, int patchesX) {
        int yb = t / (4 * (patchesX / 2));
        return yb * 2 + (t % 4) / 2;
    }

    /** Column {@code x} of token {@code t} ({@code Qwen35Vision.tokenX}). */
    static int tokenX(int t, int patchesX) {
        int rem = t % (4 * (patchesX / 2));
        return (rem / 4) * 2 + rem % 2;
    }
}
