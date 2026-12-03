package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;

/**
 * Normalizations over the last axis. Mirrors {@code com.qxotic.jinfer.kernels.Norms}.
 *
 * <p>{@code rmsnorm} ({@code Norms.rmsnorm / rmsnormRows}) and {@code rmsnormGgml} ({@code
 * Norms.rmsnormGgml / rmsnormRowsGgml}) are the same function in exact arithmetic: {@code x * w /
 * sqrt(mean(x²) + eps)}; the kernels differ only in accumulation order, which a StableHLO backend
 * chooses itself.
 */
public final class Norm {

    private Norm() {}

    /** {@code x * rsqrt(mean(x², last axis) + eps) * weight}; {@code weight} is {@code [n]}. */
    public static Value rms(HloBuilder b, Value x, Value weight, double eps) {
        Value w = b.convert(weight, HloBuilder.type(x).elementType());
        return b.mul(rmsNoWeight(b, x, eps), b.broadcastTo(w, HloBuilder.dims(x)));
    }

    /** {@code x * rsqrt(mean(x², last axis) + eps)}. */
    public static Value rmsNoWeight(HloBuilder b, Value x, double eps) {
        long[] d = HloBuilder.dims(x);
        int last = d.length - 1;
        Value ss = b.reduceSum(b.mul(x, x), last);
        Value inv = b.rsqrt(b.addScalar(b.mulScalar(ss, 1.0 / d[last]), eps));
        long[] map = new long[last];
        for (int i = 0; i < last; i++) {
            map[i] = i;
        }
        return b.mul(x, b.broadcastInDim(inv, map, d));
    }

    /**
     * {@code (x − mean) / sqrt(var + eps) · γ + β} over the last axis, the variance centered
     * ({@code Norms.layerNorm}); {@code gamma} and {@code beta} are {@code [n]}.
     */
    public static Value layer(HloBuilder b, Value x, Value gamma, Value beta, double eps) {
        long[] d = HloBuilder.dims(x);
        int last = d.length - 1;
        long[] keep = new long[last];
        for (int i = 0; i < last; i++) {
            keep[i] = i;
        }
        Value mean = b.mulScalar(b.reduceSum(x, last), 1.0 / d[last]);
        Value centered = b.sub(x, b.broadcastInDim(mean, keep, d));
        Value var = b.mulScalar(b.reduceSum(b.mul(centered, centered), last), 1.0 / d[last]);
        Value inv = b.rsqrt(b.addScalar(var, eps));
        Value y = b.mul(centered, b.broadcastInDim(inv, keep, d));
        return b.add(b.mul(y, b.broadcastTo(gamma, d)), b.broadcastTo(beta, d));
    }
}
