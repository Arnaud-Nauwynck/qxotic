package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Grouped-query attention over a linear KV cache. Mirrors {@code FlashAttention.causalPrefill},
 * {@code slidingWindowPrefill} and {@code flashDecode}, together with the K/V cache writes the
 * models do around them ({@code Convert.f32ToF16Rows} at row {@code pos}).
 *
 * <p>Layouts are jinfer's: {@code q [T, H·hd]}, {@code k, v [T, Hkv·hd]}, caches {@code [Ctx,
 * Hkv·hd]} (f16 in jinfer, any float type here). Query head {@code h} reads KV head {@code h /
 * (H/Hkv)}. Row {@code i} of the batch sits at position {@code pos + i} and attends to cache slots
 * {@code j} with {@code j ≤ pos + i}, and {@code j > pos + i − window} when {@code window > 0}. A
 * bidirectional spec ({@code FlashAttention.bidirectionalPrefill}) lets every row attend to every
 * slot below {@code pos + count} (the whole prompt, which its callers read in one batch at {@code
 * pos = 0}); padding rows stay out of every real row's view either way.
 *
 * <p>Ring caches ({@link Spec#withRing}, sliding-window layers): {@code [W, Hkv·hd]}, position
 * {@code p} in slot {@code p mod W}. The batch attends the ring as it was (each slot at the latest
 * position {@code ≤ pos − 1} it holds, {@code slot + W·floor((pos − 1 − slot)/W)}, negative when
 * never written) concatenated with its own rows, so a chunk longer than {@code W} still sees every
 * row it needs; then each slot takes the batch row of the latest real position written to it.
 *
 * <p>The cache update uses {@code dynamic_update_slice}, which clamps its start so the update fits:
 * callers must keep {@code pos + T ≤ Ctx}, also for padded batches.
 *
 * <p>Padded batches: with a {@code count}, rows {@code i ≥ count} are padding and their cache slots
 * keep their previous contents. Their outputs are computed but meaningless. Real rows never attend
 * to them, since slot {@code pos + i} is past every real row's causal limit.
 */
public final class Attention {

    private Attention() {}

    /**
     * Head geometry, scale and mask of one attention layer. {@code batchKvF32}: the batch's own
     * rows are attended with their f32 K/V, earlier positions with the cache's (as {@code
     * FlashAttention.slidingWindowPrefill / flashDecode} given {@code batchK / batchV}); otherwise
     * every position is read back from the cache (as {@code FlashAttention.causalPrefill}).
     */
    public record Spec(
            int heads,
            int kvHeads,
            int headSize,
            float scale,
            int window,
            boolean causal,
            boolean batchKvF32,
            boolean ring) {
        public Spec {
            if (heads % kvHeads != 0) {
                throw new IllegalArgumentException(heads + " heads for " + kvHeads + " KV heads");
            }
            if (ring && (window <= 0 || !causal)) {
                throw new IllegalArgumentException("a ring cache needs a causal window");
            }
        }

        public Spec(
                int heads,
                int kvHeads,
                int headSize,
                float scale,
                int window,
                boolean causal,
                boolean batchKvF32) {
            this(heads, kvHeads, headSize, scale, window, causal, batchKvF32, false);
        }

        /** Causal, no window, scale {@code 1/sqrt(headSize)}. */
        public static Spec causal(int heads, int kvHeads, int headSize) {
            return new Spec(
                    heads, kvHeads, headSize, (float) (1.0 / Math.sqrt(headSize)), 0, true, false);
        }

        public Spec withWindow(int window) {
            return new Spec(heads, kvHeads, headSize, scale, window, causal, batchKvF32, ring);
        }

        /** Every row sees every real row of the batch (no window). */
        public Spec bidirectional() {
            return new Spec(heads, kvHeads, headSize, scale, 0, false, batchKvF32, false);
        }

        /** The batch's own rows attended with their f32 K/V, not the cache's rounded copy. */
        public Spec withBatchKvF32() {
            return new Spec(heads, kvHeads, headSize, scale, window, causal, true, ring);
        }

        /**
         * The caches are rings of {@code window} rows (call after {@link #withWindow}): position
         * {@code p} lives in slot {@code p mod window}, as jinfer's sliding-window layers keep them
         * ({@code kvCacheIndex = pos & (W−1)}).
         */
        public Spec withRing() {
            return new Spec(heads, kvHeads, headSize, scale, window, causal, batchKvF32, true);
        }

        public int groups() {
            return heads / kvHeads;
        }

        public int queryDim() {
            return heads * headSize;
        }

        public int kvDim() {
            return kvHeads * headSize;
        }
    }

    /** The attention output {@code [T, H·hd]} (f32) and the updated caches. */
    public record Result(Value output, Value keyCache, Value valueCache) {}

    /**
     * Writes {@code k}, {@code v} at row {@code pos} of the caches, then attends {@code q} over
     * them. {@code pos} is a rank-0 {@code i32}.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos) {
        return gqa(b, s, q, k, v, keyCache, valueCache, pos, null);
    }

    /**
     * As {@link #gqa(HloBuilder, Spec, Value, Value, Value, Value, Value, Value)} for a padded
     * batch: only the first {@code count} rows (rank-0 {@code i32}, {@code 1 ≤ count ≤ T}) are
     * written to the caches. {@code count == null} writes all rows.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos,
            Value count) {
        return gqa(b, s, q, k, v, keyCache, valueCache, pos, count, null);
    }

    /**
     * As {@link #gqa(HloBuilder, Spec, Value, Value, Value, Value, Value, Value, Value)} with
     * per-head attention sinks ({@code gpt-oss}): {@code sinks [H]} f32 is one learned logit per
     * query head, a virtual key with value 0. It joins the softmax (max and denominator) and
     * contributes nothing to the output, as in {@code FlashAttention.slidingWindowPrefill /
     * flashDecode} given {@code sinks}. {@code sinks == null}: none.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos,
            Value count,
            Value sinks) {
        return gqa(b, s, q, k, v, keyCache, valueCache, pos, count, sinks, null);
    }

    /**
     * As {@link #gqa(HloBuilder, Spec, Value, Value, Value, Value, Value, Value, Value, Value)}
     * with a run-time choice of prefix-LM attention for the batch ({@code FlashAttention
     * .slidingWindowPrefill} with {@code bidir}, Gemma's image blocks): when {@code block} (rank-0
     * {@code i1}) is true, every real row sees every real row of the batch ({@code p ≤ pos + count
     * − 1}) and, as before, the cache causally, through its window if it has one ({@code p > pos +
     * i − window}). {@code block == null} or false: the spec's causal mask. Causal specs only.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos,
            Value count,
            Value sinks,
            Value block) {
        return gqa(b, s, q, k, v, keyCache, valueCache, pos, count, sinks, block, null);
    }

    /**
     * As {@link #gqa(HloBuilder, Spec, Value, Value, Value, Value, Value, Value, Value, Value,
     * Value)} with a per-row selection of cache cells ({@code Qwen4Exp.selected}: QSA): {@code
     * cellMask [T, Ctx]} {@code i1}, ANDed into the spec's mask, so row {@code i} attends only the
     * allowed cells. Softmax over the masked cache equals softmax over the gathered cells, up to
     * summation order. Every row must keep at least one cell (its own position, for a causal spec).
     * Linear caches only; {@code null}: no selection.
     */
    public static Result gqa(
            HloBuilder b,
            Spec s,
            Value q,
            Value k,
            Value v,
            Value keyCache,
            Value valueCache,
            Value pos,
            Value count,
            Value sinks,
            Value block,
            Value cellMask) {
        if (cellMask != null && s.ring()) {
            throw new IllegalArgumentException("a cell mask on a ring cache");
        }
        if (block != null && !s.causal()) {
            throw new IllegalArgumentException("a block flag on a bidirectional spec");
        }
        long t = HloBuilder.dims(q)[0];
        int kvh = s.kvHeads(), g = s.groups(), hd = s.headSize();
        Value kc, vc, keyRows, valueRows, keyPos;
        if (s.ring()) {
            // keys: the ring as it was (positions pos−W … pos−1), then the batch's rows
            long w = HloBuilder.dims(keyCache)[0];
            if (w != s.window()) {
                throw new IllegalArgumentException(
                        "ring of " + w + " rows for window " + s.window());
            }
            keyRows = b.concatenate(0, f32(b, keyCache), batchRows(b, s, k, keyCache));
            valueRows = b.concatenate(0, f32(b, valueCache), batchRows(b, s, v, valueCache));
            Value slot = b.iota(IntegerType.I32, 0, w);
            Value before = b.sub(pos, b.scalar(IntegerType.I32, 1));
            keyPos =
                    b.concatenate(
                            0,
                            latestAtOrBefore(b, slot, before, w),
                            b.add(
                                    b.iota(IntegerType.I32, 0, t),
                                    b.broadcastInDim(pos, new long[0], t)));
            Value n = count != null ? count : b.scalar(IntegerType.I32, t);
            kc = ringWrite(b, keyCache, k, pos, n, slot, w, t);
            vc = ringWrite(b, valueCache, v, pos, n, slot, w, t);
        } else {
            long ctx = HloBuilder.dims(keyCache)[0];
            Value zero = b.scalar(IntegerType.I32, 0);
            List<Value> at = List.of(pos, zero);
            kc = b.dynamicUpdateSlice(keyCache, rowsToWrite(b, k, keyCache, at, count), at);
            vc = b.dynamicUpdateSlice(valueCache, rowsToWrite(b, v, valueCache, at, count), at);
            keyRows = f32(b, kc);
            valueRows = f32(b, vc);
            if (s.batchKvF32()) {
                // rows past count (padding) land on slots no real row attends to
                keyRows = b.dynamicUpdateSlice(keyRows, f32(b, k), at);
                valueRows = b.dynamicUpdateSlice(valueRows, f32(b, v), at);
            }
            keyPos = b.iota(IntegerType.I32, 0, ctx);
        }
        long n = HloBuilder.dims(keyRows)[0];
        Value keys = b.reshape(keyRows, n, kvh, hd);
        Value values = b.reshape(valueRows, n, kvh, hd);
        Value qg = b.reshape(q, t, kvh, g, hd);

        // scores [Hkv, T, G, N]
        Value scores =
                b.dotGeneral(
                        qg, keys, new long[] {1}, new long[] {1}, new long[] {3}, new long[] {2});
        scores = b.mulScalar(scores, s.scale());
        long[] sd = {kvh, t, g, n};

        // mask on key positions: p ≤ pos + i (and p > pos + i − window, p ≥ 0);
        // bidirectional: p < pos + count
        Value col = b.broadcastInDim(keyPos, new long[] {3}, sd);
        Value allowed;
        if (!s.causal()) {
            Value end = b.add(pos, count != null ? count : b.scalar(IntegerType.I32, t));
            allowed = b.compare(Cmp.LT, col, b.broadcastInDim(end, new long[0], sd));
        } else {
            Value end = null;
            if (block != null) {
                Value real = count != null ? count : b.scalar(IntegerType.I32, t);
                end = b.sub(b.add(pos, real), b.scalar(IntegerType.I32, 1));
            }
            allowed = causalMask(b, s, pos, col, sd, block, end);
            if (s.ring()) {
                allowed = b.and(allowed, b.compare(Cmp.GE, col, b.splatLike(col, 0)));
            }
        }
        if (cellMask != null) {
            allowed = b.and(allowed, b.broadcastInDim(cellMask, new long[] {1, 3}, sd));
        }
        Value masked = b.select(allowed, scores, b.splatLike(scores, Double.NEGATIVE_INFINITY));

        // softmax over the keys (and the sink, a virtual key of value 0)
        long[] keep = {0, 1, 2};
        Value rowMax = b.reduceMax(masked, 3); // [Hkv, T, G]
        Value sink = null;
        if (sinks != null) {
            sink = b.broadcastInDim(b.reshape(f32(b, sinks), kvh, g), new long[] {0, 2}, kvh, t, g);
            rowMax = b.max(rowMax, sink);
        }
        Value m = b.broadcastInDim(rowMax, keep, sd);
        Value e = b.exp(b.sub(masked, m));
        Value denom = b.reduceSum(e, 3);
        if (sink != null) {
            denom = b.add(denom, b.exp(b.sub(sink, rowMax)));
        }
        Value p = b.div(e, b.broadcastInDim(denom, keep, sd));

        // [Hkv, T, G, hd] -> [T, Hkv, G, hd] -> [T, H·hd]
        Value o =
                b.dotGeneral(
                        p, values, new long[] {0}, new long[] {1}, new long[] {3}, new long[] {0});
        Value out = b.reshape(b.transpose(o, 1, 0, 2, 3), t, s.queryDim());
        return new Result(out, kc, vc);
    }

    private static Value f32(HloBuilder b, Value x) {
        return b.convert(x, FloatType.F32);
    }

    /**
     * The batch's K or V rows as attended: f32 with {@code batchKvF32}, else rounded through the
     * cache's element type (what reading them back from the cache gives).
     */
    private static Value batchRows(HloBuilder b, Spec s, Value x, Value cache) {
        return s.batchKvF32()
                ? f32(b, x)
                : f32(b, b.convert(x, HloBuilder.type(cache).elementType()));
    }

    /**
     * For each ring {@code slot} ({@code [W]} i32), the latest position {@code ≤ last} stored
     * there: {@code slot + W·floor((last − slot) / W)}; negative when none ({@code last ≥ −1}, so
     * the dividend {@code last − slot + W} is never negative and the integer division is a floor).
     */
    private static Value latestAtOrBefore(HloBuilder b, Value slot, Value last, long w) {
        Value lastS = b.broadcastInDim(last, new long[0], w);
        Value laps = b.div(b.add(b.sub(lastS, slot), b.splatLike(slot, w)), b.splatLike(slot, w));
        return b.add(slot, b.mul(b.sub(laps, b.splatLike(slot, 1)), b.splatLike(slot, w)));
    }

    /**
     * The ring after writing rows {@code [0, count)} at positions {@code pos + i}: each slot takes
     * the batch row of the latest position written to it ({@code pos + count − 1} and back), or
     * keeps its contents (the models' {@code commitKv} at slot {@code pos & (W−1)}, later rows
     * overwriting earlier ones when {@code count > W}).
     */
    private static Value ringWrite(
            HloBuilder b, Value ring, Value x, Value pos, Value count, Value slot, long w, long t) {
        Value last = b.sub(b.add(pos, count), b.scalar(IntegerType.I32, 1));
        Value row =
                b.sub(latestAtOrBefore(b, slot, last, w), b.broadcastInDim(pos, new long[0], w));
        Value written = b.compare(Cmp.GE, row, b.splatLike(row, 0));
        Value index = b.min(b.max(row, b.splatLike(row, 0)), b.splatLike(row, t - 1));
        Value fresh = b.take(b.convert(x, HloBuilder.type(ring).elementType()), index);
        long[] d = HloBuilder.dims(ring);
        return b.select(b.broadcastInDim(written, new long[] {0}, d), fresh, ring);
    }

    /**
     * {@code j ≤ pos + i} ({@code j ≤ end} instead when {@code block} holds), and {@code j > pos +
     * i − window} with a window.
     */
    private static Value causalMask(
            HloBuilder b, Spec s, Value pos, Value col, long[] sd, Value block, Value end) {
        Value row = b.iota(IntegerType.I32, 1, sd);
        Value posI = b.add(row, b.broadcastInDim(pos, new long[0], sd));
        Value upper =
                block == null
                        ? posI
                        : b.select(
                                b.broadcastInDim(block, new long[0], sd),
                                b.broadcastInDim(end, new long[0], sd),
                                posI);
        Value allowed = b.compare(Cmp.LE, col, upper);
        if (s.window() > 0) {
            Value lower = b.add(posI, b.constant(HloBuilder.type(posI), -s.window()));
            allowed = b.and(allowed, b.compare(Cmp.GT, col, lower));
        }
        return allowed;
    }

    /**
     * The {@code [T, kvDim]} block written at {@code at}: {@code x} in the cache's element type,
     * with rows {@code ≥ count} replaced by the cache's current rows (no change there).
     */
    private static Value rowsToWrite(
            HloBuilder b, Value x, Value cache, List<Value> at, Value count) {
        ElementType cacheType = HloBuilder.type(cache).elementType();
        Value fresh = b.convert(x, cacheType);
        if (count == null) {
            return fresh;
        }
        long[] d = HloBuilder.dims(x);
        Value old = b.dynamicSlice(cache, at, d);
        Value row = b.iota(IntegerType.I32, 0, d);
        Value real = b.compare(Cmp.LT, row, b.broadcastInDim(count, new long[0], d));
        return b.select(real, fresh, old);
    }
}
