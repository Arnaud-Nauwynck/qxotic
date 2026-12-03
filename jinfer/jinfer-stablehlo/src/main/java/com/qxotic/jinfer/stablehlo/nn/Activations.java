package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jota.stablehlo.ir.Value;

/** Element-wise activations that mirror {@code com.qxotic.jinfer.kernels.Activations}. */
public final class Activations {

    private Activations() {}

    /**
     * {@code Activations.softplus}: {@code x} above 20, {@code exp(x)} below −20, {@code
     * log1p(exp(x))} between.
     */
    public static Value softplus(HloBuilder b, Value x) {
        Value e = b.exp(x);
        return b.select(
                b.compare(Cmp.GT, x, b.splatLike(x, 20)),
                x,
                b.select(b.compare(Cmp.LT, x, b.splatLike(x, -20)), e, b.log1p(e)));
    }

    /** {@code sqrt(2/π)}, as {@code Activations.GELU_C}. */
    private static final double GELU_C = (float) Math.sqrt(2.0 / Math.PI);

    /**
     * tanh-approximation GELU ({@code Activations.gelu / geluInPlace}): {@code 0.5·x·(1 +
     * tanh(√(2/π)·(x + 0.044715·x³)))}. The vector kernels use a rational tanh ({@code
     * Ops.tanhVec}); this is the exact function, so parity tests see a ~1e-6 relative gap.
     */
    public static Value gelu(HloBuilder b, Value x) {
        return gelu(b, x, false);
    }

    /** {@link #gelu}, with jinfer's rational tanh ({@link #tanhRational}) when {@code rational}. */
    public static Value gelu(HloBuilder b, Value x, boolean rational) {
        Value x3 = b.mul(b.mul(x, x), x);
        Value inner = b.mulScalar(b.add(x, b.mulScalar(x3, 0.044715f)), GELU_C);
        return b.mul(b.mulScalar(x, 0.5), b.addScalar(tanh(b, inner, rational), 1));
    }

    /** {@code gelu(g) · u} ({@code Activations.geluMultiply}): GeGLU. */
    public static Value geluMultiply(HloBuilder b, Value g, Value u) {
        return b.mul(gelu(b, g), u);
    }

    /** {@link #geluMultiply} with jinfer's rational tanh when {@code rational}. */
    public static Value geluMultiply(HloBuilder b, Value g, Value u, boolean rational) {
        return b.mul(gelu(b, g, rational), u);
    }

    /**
     * {@code Activations.softcap}: {@code cap · tanh(x / cap)}; {@code x} itself when {@code cap ≤
     * 0}.
     */
    public static Value softcap(HloBuilder b, Value x, float cap) {
        return softcap(b, x, cap, false);
    }

    /** {@link #softcap} with jinfer's rational tanh when {@code rational}. */
    public static Value softcap(HloBuilder b, Value x, float cap, boolean rational) {
        return cap > 0f ? b.mulScalar(tanh(b, b.mulScalar(x, 1.0 / cap), rational), cap) : x;
    }

    private static Value tanh(HloBuilder b, Value x, boolean rational) {
        return rational ? tanhRational(b, x) : b.tanh(x);
    }

    // Ops.TANH_* (package-private there)
    private static final float TANH_CUTOFF = 5.76110792f;
    private static final float TANH_N0 = -1.60153955e-4f,
            TANH_N1 = -9.34448242e-1f,
            TANH_N2 = -2.19176636e+1f;
    private static final float TANH_D0 = 29.0915985f, TANH_D1 = 65.7667847f;

    /**
     * jinfer's rational tanh ({@code Ops.tanhVec / tanhApprox}, used by {@code geluMultiply},
     * {@code geluInPlace} and {@code softcap}): {@code y + y·N(y²)/D(y²)} on {@code y} clamped to
     * {@code ±5.76}, within ~1e-6 of {@code tanh} but not equal to it. Only for parity tests that
     * want the Java model's exact function; the default is the exact {@code tanh}.
     */
    public static Value tanhRational(HloBuilder b, Value x) {
        Value y = b.min(b.max(x, b.splatLike(x, -TANH_CUTOFF)), b.splatLike(x, TANH_CUTOFF));
        Value y2 = b.mul(y, y);
        Value num = b.addScalar(b.mul(b.addScalar(b.mulScalar(y2, TANH_N0), TANH_N1), y2), TANH_N2);
        num = b.mul(num, y2);
        Value den = b.addScalar(b.mul(b.addScalar(y2, TANH_D0), y2), TANH_D1);
        return b.add(b.mul(b.div(num, den), y), y);
    }
}
