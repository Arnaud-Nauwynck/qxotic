package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Nemotron-H's Mamba2 token mixer. Mirrors the SSM branch of {@code NemotronH.ssm}: {@code
 * Activations.softplus} on the time steps, {@code Convolutions.causalDepthwiseSilu} (with bias),
 * {@code Mamba2.scan} and {@code Mamba2.groupedRmsNorm}.
 *
 * <p>Layouts are jinfer's: the input projection {@code [T, P]} holds {@code z [inner] | xBC
 * [channels] | dt [H]} with {@code channels = inner + 2·G·N}; the convolved {@code xBC} holds
 * {@code x [H, hd] | B [G, N] | C [G, N]}; head {@code h} reads group {@code h / (H/G)}
 * (contiguous, unlike Gated DeltaNet's {@code h mod G}); the recurrent state is {@code [inner, N]}
 * ({@code [H, hd, N]}), the conv state {@code [K−1, channels]}.
 */
public final class Mamba2 {

    private Mamba2() {}

    /** Geometry of one layer: {@code heads · headDim = inner}, {@code groups} B/C groups. */
    public record Spec(int inner, int heads, int groups, int stateSize, int convKernel) {
        public Spec {
            if (heads <= 0 || inner % heads != 0 || groups <= 0 || heads % groups != 0) {
                throw new IllegalArgumentException(
                        "inner " + inner + ", heads " + heads + ", groups " + groups);
            }
        }

        public int headDim() {
            return inner / heads;
        }

        public int channels() {
            return inner + 2 * groups * stateSize;
        }

        public int projection() {
            return 2 * inner + 2 * groups * stateSize + heads;
        }
    }

    /**
     * The mixer from the input projection to the gated output, before the grouped norm and {@code
     * ssm_out}. {@code proj [T, P]}, {@code taps [channels, K]}, {@code convBias [channels]} (or
     * {@code null}), {@code a, d, dtBias [H]}, {@code convState [K−1, channels]}, {@code ssmState
     * [inner, N]}; {@code count} the real rows of a padded batch (rank-0 {@code i32}, {@code null}
     * = {@code T}) → {@code {y [T, inner], convState', ssmState'}}; outputs of rows {@code ≥ count}
     * are meaningless.
     */
    public static Value[] mixer(
            HloBuilder b,
            Spec s,
            Value proj,
            Value taps,
            Value convBias,
            Value a,
            Value d,
            Value dtBias,
            Value convState,
            Value ssmState,
            Value count) {
        long t = HloBuilder.dims(proj)[0];
        int inner = s.inner(), ch = s.channels(), h = s.heads(), hd = s.headDim();
        Value z = b.sliceAxis(proj, 1, 0, inner);
        Value xbc = b.sliceAxis(proj, 1, inner, inner + ch);
        Value dtRaw = b.sliceAxis(proj, 1, inner + ch, inner + ch + h);
        Value dt = Activations.softplus(b, b.add(dtRaw, b.broadcastTo(dtBias, t, h)));
        Value[] conv = ShortConv.causal(b, xbc, taps, convState, count);
        Value c = conv[0];
        if (convBias != null) {
            c = b.add(c, b.broadcastTo(convBias, t, ch));
        }
        c = b.silu(c);
        Value x = b.reshape(b.sliceAxis(c, 1, 0, inner), t, h, hd);
        int gn = s.groups() * s.stateSize();
        Value bm = tile(b, s, b.sliceAxis(c, 1, inner, inner + gn));
        Value cm = tile(b, s, b.sliceAxis(c, 1, inner + gn, inner + 2L * gn));
        long[] thd = {t, h, hd};
        Value dtx = b.broadcastInDim(dt, new long[] {0, 1}, thd);
        Value decay = b.exp(b.mul(dt, b.broadcastTo(a, t, h))); // [T, H]
        Value[] scan =
                scan(
                        b,
                        b.mul(x, dtx),
                        bm,
                        cm,
                        decay,
                        b.reshape(ssmState, h, hd, s.stateSize()),
                        count);
        // y = (Σ_n S·C + x·D) · silu(z)
        Value skip = b.mul(x, b.broadcastInDim(d, new long[] {1}, thd));
        Value y = b.reshape(b.add(scan[0], skip), t, inner);
        y = b.mul(y, b.silu(z));
        return new Value[] {y, conv[1], b.reshape(scan[1], inner, s.stateSize())};
    }

    /** {@code [T, G·N]} → {@code [T, H, N]}, head {@code h} = group {@code h / (H/G)}. */
    private static Value tile(HloBuilder b, Spec s, Value x) {
        long t = HloBuilder.dims(x)[0];
        int g = s.groups(), n = s.stateSize(), per = s.heads() / g;
        Value r = b.reshape(x, t, g, n);
        return b.reshape(b.broadcastInDim(r, new long[] {0, 1, 3}, t, g, per, n), t, s.heads(), n);
    }

    /**
     * The selective scan: {@code S ← S·decay + xdt ⊗ B}, {@code y = S·C}, one straight step for
     * {@code T = 1}, a {@code while} over the first {@code count} rows otherwise. {@code xdt [T, H,
     * hd]}, {@code bm, cm [T, H, N]}, {@code decay [T, H]}, {@code state [H, hd, N]} → {@code {y
     * [T, H, hd], state'}}; rows {@code ≥ count} of {@code y} are zero.
     */
    public static Value[] scan(
            HloBuilder b, Value xdt, Value bm, Value cm, Value decay, Value state, Value count) {
        long[] d = HloBuilder.dims(xdt);
        long t = d[0], h = d[1], hd = d[2], n = HloBuilder.dims(bm)[2];
        if (t == 1) {
            Value[] r =
                    step(
                            b,
                            state,
                            b.reshape(xdt, h, hd),
                            b.reshape(bm, h, n),
                            b.reshape(cm, h, n),
                            b.reshape(decay, h));
            return new Value[] {b.reshape(r[0], 1, h, hd), r[1]};
        }
        Value limit = count != null ? count : b.scalar(IntegerType.I32, t);
        List<Value> init =
                List.of(
                        b.scalar(IntegerType.I32, 0),
                        state,
                        b.splatLike(xdt, 0),
                        xdt,
                        bm,
                        cm,
                        decay,
                        limit);
        List<Value> end =
                b.whileLoop(
                        init,
                        c -> c.b().compare(Cmp.LT, c.arg(0), c.arg(7)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value i = c.arg(0);
                            Value zero = bb.scalar(IntegerType.I32, 0);
                            List<Value> at3 = List.of(i, zero, zero);
                            Value xi = bb.reshape(bb.dynamicSlice(c.arg(3), at3, 1, h, hd), h, hd);
                            Value bi = bb.reshape(bb.dynamicSlice(c.arg(4), at3, 1, h, n), h, n);
                            Value ci = bb.reshape(bb.dynamicSlice(c.arg(5), at3, 1, h, n), h, n);
                            Value gi =
                                    bb.reshape(
                                            bb.dynamicSlice(c.arg(6), List.of(i, zero), 1, h), h);
                            Value[] r = step(bb, c.arg(1), xi, bi, ci, gi);
                            Value out =
                                    bb.dynamicUpdateSlice(
                                            c.arg(2), bb.reshape(r[0], 1, h, hd), at3);
                            return List.of(
                                    bb.addScalar(i, 1),
                                    r[1],
                                    out,
                                    c.arg(3),
                                    c.arg(4),
                                    c.arg(5),
                                    c.arg(6),
                                    c.arg(7));
                        });
        return new Value[] {end.get(2), end.get(1)};
    }

    /**
     * One row: {@code S[h,p,n] ← S·decay[h] + xdt[h,p]·B[h,n]}; {@code y[h,p] = Σ_n
     * S[h,p,n]·C[h,n]}.
     */
    static Value[] step(HloBuilder b, Value s, Value xdt, Value bm, Value cm, Value decay) {
        long[] sd = HloBuilder.dims(s);
        Value decayed = b.mul(s, b.broadcastInDim(decay, new long[] {0}, sd));
        Value outer =
                b.mul(
                        b.broadcastInDim(xdt, new long[] {0, 1}, sd),
                        b.broadcastInDim(bm, new long[] {0, 2}, sd));
        Value next = b.add(decayed, outer);
        long[] batch = {0};
        Value y = b.dotGeneral(next, cm, batch, batch, new long[] {2}, new long[] {1});
        return new Value[] {y, next};
    }

    /**
     * {@code Mamba2.groupedRmsNorm}: RMS-norm over each of the {@code groups} contiguous slices of
     * the last axis, then {@code · weight} ({@code x [T, inner]}, {@code weight [inner]}).
     */
    public static Value groupedRmsNorm(
            HloBuilder b, Value x, Value weight, int groups, double eps) {
        long[] d = HloBuilder.dims(x);
        long t = d[0], inner = d[1];
        Value grouped = b.reshape(x, t, groups, inner / groups);
        Value normed = b.reshape(Norm.rmsNoWeight(b, grouped, eps), t, inner);
        Value w = b.convert(weight, HloBuilder.type(x).elementType());
        return b.mul(normed, b.broadcastTo(w, d));
    }
}
