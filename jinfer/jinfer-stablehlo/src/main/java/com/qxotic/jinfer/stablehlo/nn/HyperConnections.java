package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jota.stablehlo.ir.Value;

/**
 * Hyper-connections (Qwen4 {@code qwen4exp}, {@code Qwen4Exp.mix / combine / groupedNorm}): the
 * residual is {@code hc} parallel streams of {@code dim}, the wide residual {@code R [T, hc·dim]}
 * (stream-major: stream {@code k} is columns {@code [k·dim, (k+1)·dim)}). A sub-block reads one
 * mixed stream ({@link #mix}) and its output is scattered back into every stream ({@link
 * #combine}).
 *
 * <p>Weights of a mixer with prefix {@code p} (e.g. {@code blk.0.hc_attn}): {@code p_norm.weight
 * [hc·dim]} (one gamma per stream), {@code p_down_inject.weight [low + hc, hc·dim]} ({@link
 * Layout#MERGED}) or {@code p_down.weight [low, hc·dim]} + {@code p_inject.weight [hc, hc·dim]}
 * ({@link Layout#SEPARATE}), {@code p_up.weight [hc·dim, low]}. A head mixer ({@link Layout#HEAD},
 * {@code output_hc}) has no inject rows: it is the model's output norm.
 */
public final class HyperConnections {

    private HyperConnections() {}

    /** Where a mixer's scatter weights ({@code inject}) live. */
    public enum Layout {
        /** {@code p_down_inject.weight}: the down rows then the {@code hc} inject rows. */
        MERGED,
        /** {@code p_down.weight} and {@code p_inject.weight}. */
        SEPARATE,
        /** {@code p_down.weight} only: a head mixer, no {@link #combine} follows. */
        HEAD
    }

    /** {@code streams} streams of {@code dim}, the mixer's low rank, the RMS norm epsilon. */
    public record Spec(int streams, int dim, int lowRank, float eps) {
        public int wide() {
            return streams * dim;
        }
    }

    /**
     * The mixed stream {@code [T, dim]} and the pre-sigmoid scatter weights {@code [T, hc]} for
     * {@link #combine} ({@code null} for a {@link Layout#HEAD} mixer).
     */
    public record Mix(Value mixed, Value inject) {}

    /**
     * Each of the {@code hc} streams of {@code x [T, hc·dim]} RMS-normed alone and scaled by its
     * own gamma ({@code gamma [hc·dim]}, stream-major), as {@code Qwen4Exp.groupedNorm}.
     */
    public static Value groupedNorm(HloBuilder b, Value x, Value gamma, Spec s) {
        long t = HloBuilder.dims(x)[0];
        Value streams = b.reshape(x, t, s.streams(), s.dim());
        Value g =
                b.reshape(b.convert(gamma, HloBuilder.type(x).elementType()), s.streams(), s.dim());
        Value normed =
                b.mul(
                        Norm.rmsNoWeight(b, streams, s.eps()),
                        b.broadcastTo(g, t, s.streams(), s.dim()));
        return b.reshape(normed, t, s.wide());
    }

    /**
     * {@code Qwen4Exp.mix}: {@code N = groupedNorm(R)}; {@code L = [down | inject]·N / hc}; {@code
     * m = Σ_k (N ⊙ σ(up·silu(L_down)))_k / hc}. Returns {@code m} and {@code L_inject}.
     */
    public static Mix mix(
            HloBuilder b, WeightValues wv, String prefix, Layout layout, Value r, Spec s) {
        long t = HloBuilder.dims(r)[0];
        int low = s.lowRank(), hc = s.streams();
        double scale = 1.0 / hc;
        Value n = groupedNorm(b, r, wv.get(prefix + "_norm.weight"), s);
        Value down, inject;
        switch (layout) {
            case MERGED -> {
                Value both = b.mulScalar(wv.linear(prefix + "_down_inject.weight", n), scale);
                down = b.sliceAxis(both, 1, 0, low);
                inject = b.sliceAxis(both, 1, low, low + hc);
            }
            case SEPARATE -> {
                down = b.mulScalar(wv.linear(prefix + "_down.weight", n), scale);
                inject = b.mulScalar(wv.linear(prefix + "_inject.weight", n), scale);
            }
            case HEAD -> {
                down = b.mulScalar(wv.linear(prefix + "_down.weight", n), scale);
                inject = null;
            }
            default -> throw new AssertionError(layout);
        }
        Value gate = wv.linear(prefix + "_up.weight", b.silu(down));
        Value gated = b.reshape(b.mul(n, b.logistic(gate)), t, hc, s.dim());
        Value mixed = b.mulScalar(b.reduceSum(gated, 1), scale);
        return new Mix(mixed, inject);
    }

    /**
     * {@code Qwen4Exp.combine}: {@code R[:, k] += 2·σ(inject[:, k]) · branch} for every stream
     * {@code k}; {@code branch [T, dim]}, {@code inject [T, hc]} (the last {@link #mix}'s).
     */
    public static Value combine(HloBuilder b, Value r, Value branch, Value inject, Spec s) {
        long t = HloBuilder.dims(r)[0];
        long[] wide = {t, s.streams(), s.dim()};
        Value weight = b.mulScalar(b.logistic(inject), 2);
        Value add =
                b.mul(
                        b.broadcastInDim(branch, new long[] {0, 2}, wide),
                        b.broadcastInDim(weight, new long[] {0, 1}, wide));
        return b.add(r, b.reshape(add, t, s.wide()));
    }

    /** The wide residual of embeddings {@code x [T, dim]}: {@code hc} copies of each row. */
    public static Value widen(HloBuilder b, Value x, Spec s) {
        long t = HloBuilder.dims(x)[0];
        return b.reshape(
                b.broadcastInDim(x, new long[] {0, 2}, t, s.streams(), s.dim()), t, s.wide());
    }
}
