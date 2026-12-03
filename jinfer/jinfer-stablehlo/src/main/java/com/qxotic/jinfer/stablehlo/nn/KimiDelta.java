package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jota.stablehlo.ir.Value;

/**
 * Kimi Delta Attention token mixer (BailingMoE3's recurrent layers). Mirrors {@code
 * KimiDeltaAttention.gates / normalizeQk / scan / postNorm}; the three causal convolutions are
 * {@link DeltaNet#causalConvSilu}, the recurrence is {@link DeltaNet#scan} with a per-channel
 * decay.
 *
 * <p>Layouts are jinfer's: Q, K, V, the decay gate and the output gate are {@code [T, H·hd]} (head
 * {@code h} at columns {@code [h·hd, (h+1)·hd)}), beta {@code [T, H]}, the recurrent state {@code
 * [H, hd(j), hd(i)]} (value channel {@code j}, key channel {@code i}).
 */
public final class KimiDelta {

    private KimiDelta() {}

    /**
     * Decay gate and write strength. {@code x = projection + dtBias} per channel; the gate is
     * {@code lowerBound · sigmoid(x · a_h)} ({@code safe}) or {@code a_h · softplus(x)} (legacy;
     * the kernel's softplus: {@code x} above 20, {@code log1p(exp(x))} otherwise); {@code β =
     * sigmoid(betaProjection)}. {@code projection [T, H·hd]}, {@code betaProjection [T, H]}, {@code
     * dtBias [H·hd]}, {@code a [H]} → {@code {gate [T, H, hd], beta [T, H]}}.
     */
    public static Value[] gates(
            HloBuilder b,
            Value projection,
            Value betaProjection,
            Value dtBias,
            Value a,
            int heads,
            int headDim,
            boolean safe,
            float lowerBound) {
        long t = HloBuilder.dims(projection)[0];
        long[] d = {t, heads, headDim};
        Value x =
                b.add(
                        b.reshape(projection, d),
                        b.broadcastInDim(b.reshape(dtBias, heads, headDim), new long[] {1, 2}, d));
        Value ah = b.broadcastInDim(b.reshape(a, heads), new long[] {1}, d);
        Value gate;
        if (safe) {
            gate = b.mulScalar(b.logistic(b.mul(x, ah)), lowerBound);
        } else {
            Value soft = b.select(b.compare(Cmp.GT, x, b.splatLike(x, 20)), x, b.log1p(b.exp(x)));
            gate = b.mul(ah, soft);
        }
        return new Value[] {gate, b.logistic(betaProjection)};
    }

    /**
     * Per-head L2 normalization {@code x / sqrt(Σx² + eps)} ({@code
     * KimiDeltaAttention.normalizeQk}, one side): {@code x [T, H·hd]} → {@code [T, H, hd]}.
     */
    public static Value l2(HloBuilder b, Value x, int heads, int headDim, float eps) {
        long t = HloBuilder.dims(x)[0];
        long[] d = {t, heads, headDim};
        Value r = b.reshape(x, d);
        Value inv = b.rsqrt(b.addScalar(b.reduceSum(b.mul(r, r), 2), eps));
        return b.mul(r, b.broadcastInDim(inv, new long[] {0, 1}, d));
    }

    /**
     * The recurrence ({@code KimiDeltaAttention.scan}): {@code q, k} L2-normalized {@code [T, H,
     * hd]}, {@code v [T, H·hd]}, {@code gate [T, H, hd]}, {@code beta [T, H]}, {@code state [H, hd,
     * hd]}; outputs scaled by {@code 1/sqrt(hd)} (here: {@code q} is). Only the first {@code count}
     * rows are scanned ({@code null}: all). → {@code {out [T, H, hd], state'}}.
     */
    public static Value[] scan(
            HloBuilder b,
            Value q,
            Value k,
            Value v,
            Value gate,
            Value beta,
            Value state,
            Value count) {
        long[] d = HloBuilder.dims(q);
        Value qs = b.mulScalar(q, 1.0 / Math.sqrt(d[2]));
        return DeltaNet.scan(b, qs, k, b.reshape(v, d), gate, beta, state, count);
    }

    /**
     * Per-head RMS norm then a sigmoid output gate ({@code KimiDeltaAttention.postNorm}): {@code o
     * · rsqrt(mean(o²) + eps) · w · sigmoid(g)}. {@code o [T, H, hd]}, {@code g [T, H·hd]}, {@code
     * w [hd]} → {@code [T, H·hd]}.
     */
    public static Value postNorm(HloBuilder b, Value o, Value g, Value w, float eps) {
        long[] d = HloBuilder.dims(o);
        Value gated = b.mul(Norm.rms(b, o, w, eps), b.logistic(b.reshape(g, d)));
        return b.reshape(gated, d[0], d[1] * d[2]);
    }

    /**
     * Multiplies each head of {@code x [T, H·hd]} by {@code sigmoid(g)}, {@code g [T, H}} ({@code
     * KimiDeltaAttention.headSigmoidMultiply}).
     */
    public static Value headSigmoid(HloBuilder b, Value x, Value g) {
        long[] gd = HloBuilder.dims(g);
        long t = gd[0], h = gd[1];
        long hd = HloBuilder.dims(x)[1] / h;
        long[] d = {t, h, hd};
        Value s = b.broadcastInDim(b.logistic(g), new long[] {0, 1}, d);
        return b.reshape(b.mul(b.reshape(x, d), s), t, h * hd);
    }
}
