package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Qwen4's n-gram per-layer embeddings ({@code Qwen4Exp.pleEmbeddings / ple}): each row hashes its
 * token and its {@code ngram − 1} predecessors into {@code (ngram − 1)·perGram} table rows ({@link
 * #rows}), whose embeddings are injected into the wide residual of one layer through a key / query
 * gate and a dilated causal convolution ({@link #inject}).
 *
 * <p>State: the window of the {@code ngram − 1} tokens before {@code pos} ({@code [ngram − 1]} i32,
 * oldest first, {@code -1} for a position before 0: a fresh zero slot counts as {@code -1} where
 * its positions are negative, so the program starts from zeros) and the convolution history ({@code
 * [(K − 1)·ngram, hc·dim]} f32).
 */
public final class Ple {

    private Ple() {}

    /**
     * The hash ({@code multipliers [ngram]}, per head {@code offsets} and {@code vocabs}, the EOS
     * that cuts a window), the table's {@code headDim}, the conv {@code kernel}, the streams.
     */
    public record Spec(
            int ngram,
            int perGram,
            long[] multipliers,
            int[] offsets,
            int[] vocabs,
            int eos,
            int headDim,
            int kernel,
            HyperConnections.Spec streams) {
        public int heads() {
            return (ngram - 1) * perGram;
        }

        public int window() {
            return ngram - 1;
        }

        public int historyRows() {
            return (kernel - 1) * ngram;
        }
    }

    /**
     * The table rows {@code [T·heads]} i32 (row-major {@code [T, heads]}) of {@code tokens [T]} at
     * {@code pos}, and the window after the batch's {@code count} real rows ({@code count} null:
     * all {@code T}). In unsigned 64-bit, products wrapping: {@code mixed_n = ⊕_{j<n} ctx[j]·m[j]},
     * {@code row = mixed_n mod vocab[h] + offset[h]}; a missing predecessor or an EOS cuts the
     * window: it and every older position read as EOS.
     */
    public static Value[] rows(
            HloBuilder b, Spec s, Value tokens, Value window, Value pos, Value count) {
        int t = Math.toIntExact(HloBuilder.dims(tokens)[0]);
        int keep = s.window();
        IntegerType u64 = IntegerType.unsigned(64);
        // the window's entry j is (keep − j) positions before pos: none when that is negative
        Value back = b.constantI32(range(keep, -1), keep); // keep, keep−1, ..., 1
        Value at = b.sub(b.broadcastInDim(pos, new long[0], keep), back);
        Value none = b.constantI32(filled(keep, -1), keep);
        Value effective =
                b.select(b.compare(Cmp.LT, at, b.constantI32(new int[keep], keep)), none, window);
        Value seq = b.concatenate(0, effective, tokens); // [keep + T]
        Value eos = b.constantI32(filled(t, s.eos()), t);
        Value zero = b.constantI32(new int[t], t);
        Value[] ctx = new Value[s.ngram()];
        ctx[0] = tokens;
        Value cut = null;
        for (int k = 1; k < s.ngram(); k++) {
            Value prev = b.sliceAxis(seq, 0, keep - k, keep - k + t);
            Value stop = b.or(b.compare(Cmp.LT, prev, zero), b.compare(Cmp.EQ, prev, eos));
            cut = cut == null ? stop : b.or(cut, stop);
            ctx[k] = b.select(cut, eos, prev);
        }
        Value[] products = new Value[s.ngram()];
        for (int j = 0; j < s.ngram(); j++) {
            products[j] =
                    b.mul(
                            b.convert(ctx[j], u64),
                            b.constantI64(u64, filled(t, s.multipliers()[j]), t));
        }
        Value[] heads = new Value[s.heads()];
        Value mixed = products[0];
        for (int n = 2; n <= s.ngram(); n++) {
            mixed = b.xor(mixed, products[n - 1]);
            for (int g = 0; g < s.perGram(); g++) {
                int h = (n - 2) * s.perGram() + g;
                Value rem =
                        b.remainder(mixed, b.constantI64(u64, filled(t, (long) s.vocabs()[h]), t));
                Value row =
                        b.add(
                                b.convert(rem, IntegerType.I32),
                                b.constantI32(filled(t, s.offsets()[h]), t));
                heads[h] = b.reshape(row, t, 1);
            }
        }
        Value rows = b.reshape(b.concatenate(1, heads), (long) t * s.heads());
        Value next =
                count == null
                        ? b.sliceAxis(seq, 0, t, t + keep)
                        : b.dynamicSlice(seq, List.of(count), keep);
        return new Value[] {rows, next};
    }

    /**
     * The embeddings {@code [T, heads·headDim]} of {@link #rows}: rows of {@code
     * per_layer_token_embd.weight}, times {@code per_layer_token_embd.scale} when {@code scaled}.
     */
    public static Value embeddings(
            HloBuilder b, WeightValues wv, Spec s, Value rows, boolean scaled) {
        long t = HloBuilder.dims(rows)[0] / s.heads();
        Value e =
                b.reshape(
                        wv.rows("per_layer_token_embd.weight", rows),
                        t,
                        (long) s.heads() * s.headDim());
        if (scaled) {
            Value scale = b.reshape(wv.get("per_layer_token_embd.scale"));
            e = b.mul(e, b.broadcastInDim(scale, new long[0], HloBuilder.dims(e)));
        }
        return e;
    }

    /**
     * {@code Qwen4Exp.ple} on the wide residual {@code r [T, hc·dim]} with the batch's embeddings
     * {@code e [T, dim]}: per stream {@code d = K_k·Q_k/√dim}, {@code g = σ(sign(d)·√max(|d|,
     * 1e-6))}, {@code G = V·g}; {@code r + G + silu(Σ_k taps[k] ⊙ padded[t + k·ngram])} over {@code
     * padded = [history; groupedNorm(G)]}. Returns {@code r'} and the history after {@code count}
     * real rows.
     */
    public static Value[] inject(
            HloBuilder b,
            WeightValues wv,
            String prefix,
            Spec s,
            Value r,
            Value e,
            Value history,
            Value count) {
        HyperConnections.Spec hs = s.streams();
        int t = Math.toIntExact(HloBuilder.dims(r)[0]);
        int hc = hs.streams(), dim = hs.dim(), wide = hs.wide();
        Value k =
                HyperConnections.groupedNorm(
                        b,
                        wv.linear(prefix + "ple_key.weight", e),
                        wv.get(prefix + "ple_norm_key.weight"),
                        hs);
        Value v = wv.linear(prefix + "ple_value.weight", e);
        Value q = HyperConnections.groupedNorm(b, r, wv.get(prefix + "ple_norm_query.weight"), hs);
        Value d =
                b.mulScalar(
                        b.reduceSum(b.reshape(b.mul(k, q), t, hc, dim), 2),
                        (float) (1 / Math.sqrt(dim)));
        Value mag = b.sqrt(b.max(b.abs(d), b.splatLike(d, 1e-6f)));
        Value g = b.logistic(b.mul(b.sign(d), mag)); // [T, hc]
        long[] shape = {t, hc, dim};
        Value gated =
                b.reshape(
                        b.mul(
                                b.broadcastInDim(v, new long[] {0, 2}, shape),
                                b.broadcastInDim(g, new long[] {0, 1}, shape)),
                        t,
                        wide);
        Value normed =
                HyperConnections.groupedNorm(b, gated, wv.get(prefix + "ple_norm_conv.weight"), hs);
        int hist = s.historyRows();
        Value padded = hist == 0 ? normed : b.concatenate(0, history, normed);
        // [wide, K] in the file (channel-major): one row of per-channel weights per tap here
        Value taps =
                b.transpose(
                        b.reshape(wv.get(prefix + "ple_conv1d.weight"), wide, s.kernel()), 1, 0);
        Value out = null;
        for (int tap = 0; tap < s.kernel(); tap++) {
            Value x = b.sliceAxis(padded, 0, (long) tap * s.ngram(), (long) tap * s.ngram() + t);
            Value w =
                    b.broadcastInDim(
                            b.sliceAxis(taps, 0, tap, tap + 1), new long[] {0, 1}, t, wide);
            Value term = b.mul(x, w);
            out = out == null ? term : b.add(out, term);
        }
        Value next = b.add(r, b.add(gated, b.silu(out)));
        Value newHistory;
        if (hist == 0) {
            newHistory = null;
        } else if (count == null) {
            newHistory = b.sliceAxis(padded, 0, t, t + hist);
        } else {
            newHistory =
                    b.dynamicSlice(
                            padded, List.of(count, b.scalar(IntegerType.I32, 0)), hist, wide);
        }
        return new Value[] {next, newHistory};
    }

    private static int[] range(int from, int step) {
        int[] out = new int[from];
        for (int i = 0; i < from; i++) {
            out[i] = from + i * step;
        }
        return out;
    }

    private static int[] filled(int n, int value) {
        int[] out = new int[n];
        java.util.Arrays.fill(out, value);
        return out;
    }

    private static long[] filled(int n, long value) {
        long[] out = new long[n];
        java.util.Arrays.fill(out, value);
        return out;
    }
}
