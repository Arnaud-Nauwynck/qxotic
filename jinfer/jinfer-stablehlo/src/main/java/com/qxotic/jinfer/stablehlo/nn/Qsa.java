package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Qwen4's pooled sparse attention selection ({@code Qwen4Exp.indexerKeys / selected}): an indexer
 * scores pools of {@code pool} consecutive cache cells, and each row past the dense prefix attends
 * only the cells of its {@code topK / pool} best pools plus its open tail. Static shapes: the
 * selection is a {@code [T, Ctx]} cell mask for {@link Attention#gqa} (no gather of cells).
 *
 * <p>The indexer cache {@code [Ctx, 2·width]} (f16, as the Java model's) holds each cell's raw key
 * in columns {@code [0, width)} and, in the row of each complete pool's last cell, the pool's key
 * in {@code [width, 2·width)}: the mean of the members' f16 raw keys, RMS-normed, rotated to the
 * first member's position (text only: {@code p·pool}), f16. The program writes that half for
 * checkpoints but never reads it: the pooled keys of all {@code Ctx/pool} pools are recomputed from
 * the raw half each call ({@code O(Ctx·width)}).
 *
 * <p>Ties. Scores are sums of ReLUs, so pools whose heads all score below zero tie at 0. The Java
 * model replays libstdc++'s {@code partial_sort} heap ({@code Qwen4ExpTopK}), which keeps or drops
 * tied pools by its own moves; this block keeps the lowest pool indices ({@link HloBuilder#topK}).
 * The two differ only when tied scores straddle the cut.
 *
 * <p>Weights of a layer with prefix {@code p}: {@code p indexer.q_proj.weight [heads·width, dim]},
 * {@code indexer.k_proj.weight [width, dim]}, {@code indexer.q_norm.weight}, {@code
 * indexer.k_norm.weight} ({@code [width]}).
 */
public final class Qsa {

    private Qsa() {}

    /** {@code heads} indexer heads of {@code width}, pools of {@code pool}, budget {@code topK}. */
    public record Spec(int heads, int width, int pool, int topK, float eps) {
        /** Pools kept per row. */
        public int budget() {
            return topK / pool;
        }

        /** Positions attended densely: rank {@code r} sees {@code (r+1)/pool} pools. */
        public int denseRows() {
            return topK + pool - 1;
        }
    }

    /**
     * Writes the batch's raw keys (its {@code count} real rows, all {@code T} when {@code count} is
     * null) at {@code pos} and the keys of the pools complete after it; returns the new cache and
     * the pooled keys of every pool {@code [Ctx/pool, width]} (f32 of the f16 values).
     */
    public static Value[] keys(
            HloBuilder b,
            WeightValues wv,
            String prefix,
            Spec s,
            Value m,
            Value cache,
            Value pos,
            Value count,
            Rope.Tables rope) {
        return keys(b, wv, prefix, s, m, cache, pos, count, rope, null);
    }

    /**
     * {@link #keys(HloBuilder, WeightValues, String, Spec, Value, Value, Value, Value,
     * Rope.Tables)} with each pool's key rotated by {@code pooledCosSin} ({@code [Ctx/pool, lanes]}
     * cos and sin: the position of the pool's first cell, which media rows move off its cache
     * index); null: by {@code rope} at {@code p·pool}.
     */
    public static Value[] keys(
            HloBuilder b,
            WeightValues wv,
            String prefix,
            Spec s,
            Value m,
            Value cache,
            Value pos,
            Value count,
            Rope.Tables rope,
            Value[] pooledCosSin) {
        long t = HloBuilder.dims(m)[0];
        long ctx = HloBuilder.dims(cache)[0];
        int w = s.width(), pool = s.pool();
        long pools = ctx / pool;
        Value zero = b.scalar(IntegerType.I32, 0);
        Value raw = b.convert(wv.linear(prefix + "indexer.k_proj.weight", m), FloatType.F16);
        Value rawHalf = b.sliceAxis(cache, 1, 0, w);
        Value pooledHalf = b.sliceAxis(cache, 1, w, 2L * w);
        List<Value> at = List.of(pos, zero);
        if (count != null) {
            Value old = b.dynamicSlice(rawHalf, at, t, w);
            Value row = b.iota(IntegerType.I32, 0, t, w);
            raw =
                    b.select(
                            b.compare(Cmp.LT, row, b.broadcastInDim(count, new long[0], t, w)),
                            raw,
                            old);
        }
        rawHalf = b.dynamicUpdateSlice(rawHalf, raw, at);

        // pool p: mean of its members' f16 raw keys, normed, rotated to p·pool, rounded to f16
        Value members =
                b.reshape(
                        b.convert(b.sliceAxis(rawHalf, 0, 0, pools * pool), FloatType.F32),
                        pools,
                        pool,
                        w);
        Value mean = b.mulScalar(b.reduceSum(members, 1), 1.0f / pool);
        Value normed = Norm.rms(b, mean, wv.get(prefix + "indexer.k_norm.weight"), s.eps());
        Value[] cs = pooledCosSin;
        if (cs == null) {
            Value first =
                    b.mul(
                            b.iota(IntegerType.I32, 0, pools),
                            b.constantI32(filled(pools, pool), pools));
            cs = Rope.cosSin(b, first, rope);
        }
        Value rotated =
                b.reshape(Rope.neox(b, b.reshape(normed, pools, 1, w), cs[0], cs[1]), pools, w);
        Value pooled16 = b.convert(rotated, FloatType.F16);

        // the pooled half: each complete pool's key in its last member's row
        Value spread =
                b.reshape(
                        b.broadcastInDim(pooled16, new long[] {0, 2}, pools, pool, w),
                        pools * pool,
                        w);
        if (pools * pool < ctx) {
            spread = b.concatenate(0, spread, b.sliceAxis(pooledHalf, 0, pools * pool, ctx));
        }
        Value cell = b.iota(IntegerType.I32, 0, ctx, w);
        Value last =
                b.compare(
                        Cmp.EQ,
                        b.remainder(cell, b.splatLike(cell, pool)),
                        b.splatLike(cell, pool - 1));
        Value end = b.add(pos, count != null ? count : b.scalar(IntegerType.I32, t));
        Value complete = b.compare(Cmp.LT, cell, b.broadcastInDim(end, new long[0], ctx, w));
        pooledHalf = b.select(b.and(last, complete), spread, pooledHalf);
        return new Value[] {
            b.concatenate(1, rawHalf, pooledHalf), b.convert(pooled16, FloatType.F32)
        };
    }

    /**
     * The cells {@code [T, Ctx]} each row attends: every cell for a row in the dense prefix ({@code
     * pos + i < denseRows}); else the cells of its {@code budget} best-scoring complete pools and
     * its open tail {@code c ≥ visible·pool} ({@code visible = (pos+i+1)/pool}), the causal limit
     * applied by {@link Attention#gqa}. Scores: {@code Σ_h relu(Q_h · pooled_p) / √width}, {@code Q
     * = rope(rms(q_proj·m))} per head at the row's position ({@code cos}, {@code sin} {@code [T,
     * lanes]}).
     */
    public static Value cells(
            HloBuilder b,
            WeightValues wv,
            String prefix,
            Spec s,
            Value m,
            Value pooled,
            Value cos,
            Value sin,
            Value pos,
            long ctx) {
        long t = HloBuilder.dims(m)[0];
        long pools = HloBuilder.dims(pooled)[0];
        int w = s.width(), pool = s.pool(), budget = s.budget();
        Value q = b.reshape(wv.linear(prefix + "indexer.q_proj.weight", m), t, s.heads(), w);
        q =
                Rope.neox(
                        b,
                        Norm.rms(b, q, wv.get(prefix + "indexer.q_norm.weight"), s.eps()),
                        cos,
                        sin);
        // [T, heads, P]
        Value scores =
                b.dotGeneral(q, pooled, new long[0], new long[0], new long[] {2}, new long[] {1});
        scores = b.max(scores, b.splatLike(scores, 0));
        Value score = b.mulScalar(b.reduceSum(scores, 1), (float) (1 / Math.sqrt(w)));

        Value rank = b.add(b.iota(IntegerType.I32, 0, t), b.broadcastInDim(pos, new long[0], t));
        Value visible = b.div(b.addScalar(rank, 1), b.splatLike(rank, pool)); // [T]
        Value poolIndex = b.iota(IntegerType.I32, 1, t, pools);
        Value seen =
                b.compare(Cmp.LT, poolIndex, b.broadcastInDim(visible, new long[] {0}, t, pools));
        score = b.select(seen, score, b.splatLike(score, Double.NEGATIVE_INFINITY));
        Value top = select(b, score, visible, rank, budget, s.denseRows()); // [T, budget]

        long[] tbp = {t, budget, pools};
        Value hit =
                b.compare(
                        Cmp.EQ,
                        b.broadcastInDim(top, new long[] {0, 1}, tbp),
                        b.iota(IntegerType.I32, 2, tbp));
        Value kept = b.reduce(hit, 0, "or", 1); // [T, P]
        Value keptCells =
                b.reshape(
                        b.broadcastInDim(kept, new long[] {0, 1}, t, pools, pool), t, pools * pool);
        if (pools * pool < ctx) {
            keptCells =
                    b.concatenate(
                            1,
                            keptCells,
                            b.constant(
                                    com.qxotic.jota.stablehlo.type.TensorType.of(
                                            IntegerType.I1, t, ctx - pools * pool),
                                    0));
        }
        Value cell = b.iota(IntegerType.I32, 1, t, ctx);
        Value tailStart = b.mul(visible, b.splatLike(visible, pool)); // [T]
        Value tail = b.compare(Cmp.GE, cell, b.broadcastInDim(tailStart, new long[] {0}, t, ctx));
        Value dense = b.compare(Cmp.LT, rank, b.splatLike(rank, s.denseRows())); // [T]
        return b.or(b.or(keptCells, tail), b.broadcastInDim(dense, new long[] {0}, t, ctx));
    }

    /**
     * The {@code budget} pools each row keeps, as {@code ggml_top_k} on the CPU picks them ({@code
     * Qwen4ExpTopK}): libstdc++'s {@code __partial_sort} under {@code >}, a heap of the first
     * {@code budget} pools, then each later visible pool replacing the heap's smallest when
     * strictly larger. It differs from a stable top-k only in which pools tied at the cut are kept.
     * Pools that every indexer head scores below zero all tie at 0, and the cut often falls among
     * them. So the heap is replayed when a selecting row ({@code rank ≥ denseRows}) has a tie at
     * the cut; else the stable top-k is used (the same set).
     *
     * <p>The replay is one {@code stablehlo.while}: its first {@code budget/2} steps are {@code
     * make_heap}, the later ones offer the pools {@code budget…} to the root. It is vectorized over
     * the rows, and each {@code __adjust_heap} is computed in closed form (see {@link #adjust}).
     */
    public static Value select(
            HloBuilder b, Value score, Value visible, Value rank, int budget, int denseRows) {
        long t = HloBuilder.dims(score)[0];
        long pools = HloBuilder.dims(score)[1];
        HloBuilder.TopK top = b.topK(score, budget);
        if (!TIE_REPLAY.orElse(true)) {
            // the stable top-k: no loop, no readback on IREE; ties at the cut may keep other pools
            // than the Java model's heap (see TIE_REPLAY)
            return top.indices();
        }
        // a tie at the cut: more scores ≥ the budget-th largest than the budget
        Value cut = b.reshape(b.sliceAxis(top.values(), 1, budget - 1, budget), t); // [T]
        Value atLeast = b.compare(Cmp.GE, score, b.broadcastInDim(cut, new long[] {0}, t, pools));
        Value count = b.reduceSum(b.convert(atLeast, IntegerType.I32), 1); // [T]
        Value tied = b.compare(Cmp.GT, count, b.splatLike(count, budget));
        Value selecting = b.compare(Cmp.GE, rank, b.splatLike(rank, denseRows));
        Value replay = b.reduce(b.and(tied, selecting), 0, "or", 0); // i1 scalar

        // steps [0, make): make_heap's adjust(parent = make-1-q); then pool budget + q - make
        int make = budget >= 2 ? (budget - 2) / 2 + 1 : 0;
        Value last = b.reshape(b.sliceAxis(visible, 0, t - 1, t)); // the last row sees the most
        Value scan =
                b.max(
                        b.sub(
                                b.min(last, b.scalar(IntegerType.I32, pools)),
                                b.scalar(IntegerType.I32, budget)),
                        b.scalar(IntegerType.I32, 0));
        // No replay: one step, its heap discarded below. The gate is in the bound, not carried:
        // IREE fails at run time ("transient buffer has not been committed") when the loop can run
        // zero times.
        Value steps =
                b.select(
                        replay,
                        b.max(b.addScalar(scan, make), b.scalar(IntegerType.I32, 1)),
                        b.scalar(IntegerType.I32, 1));
        List<Value> replayed =
                b.whileLoop(
                        List.of(
                                b.scalar(IntegerType.I32, 0),
                                b.iota(IntegerType.I32, 1, t, budget),
                                b.sliceAxis(score, 1, 0, budget),
                                score,
                                visible,
                                steps),
                        c -> c.b().compare(Cmp.LT, c.arg(0), c.arg(5)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value q = c.arg(0);
                            Value building =
                                    bb.compare(Cmp.LT, q, bb.scalar(IntegerType.I32, make));
                            Value parent = bb.sub(bb.scalar(IntegerType.I32, make - 1), q);
                            Value offered = bb.addScalar(q, budget - make);
                            Value hole = bb.select(building, parent, bb.scalar(IntegerType.I32, 0));
                            Value pick = bb.select(building, parent, offered);
                            Value value = column(bb, c.arg(3), pick, t);
                            Value rootScore = bb.reshape(bb.sliceAxis(c.arg(2), 1, 0, 1), t);
                            Value offer =
                                    bb.and(
                                            bb.compare(
                                                    Cmp.LT,
                                                    bb.broadcastInDim(offered, new long[0], t),
                                                    c.arg(4)),
                                            bb.compare(Cmp.GT, value, rootScore));
                            Value active =
                                    bb.or(bb.broadcastInDim(building, new long[0], t), offer);
                            Value[] h =
                                    adjust(
                                            bb,
                                            c.arg(1),
                                            c.arg(2),
                                            hole,
                                            bb.broadcastInDim(pick, new long[0], t),
                                            value,
                                            active,
                                            budget);
                            return List.of(
                                    bb.addScalar(q, 1), h[0], h[1], c.arg(3), c.arg(4), c.arg(5));
                        });
        return b.select(
                b.broadcastInDim(replay, new long[0], t, budget), replayed.get(1), top.indices());
    }

    /**
     * Whether {@link #select} replays libstdc++'s heap for the rows with a tie at the cut (the Java
     * model's choice, default {@code true}). Unset, the select is a stable top-k: no {@code
     * stablehlo.while}, so IREE needs no per-step readback, but at tied cuts it keeps other pools
     * than the Java heap, and at Qwen4's real shapes most selections tie (score 0).
     */
    public static final ScopedValue<Boolean> TIE_REPLAY = ScopedValue.newInstance();

    /** {@code score[:, i]} for a scalar {@code i}: {@code [T]}. */
    private static Value column(HloBuilder b, Value score, Value i, long t) {
        return b.reshape(b.dynamicSlice(score, List.of(b.scalar(IntegerType.I32, 0), i), t, 1), t);
    }

    /**
     * libstdc++ {@code __adjust_heap} under {@code >} per row where {@code active}, with the same
     * result as {@code Qwen4ExpTopK.adjust}: sink the hole from {@code hole} (a scalar, the same
     * for all rows) to a leaf, then push {@code value} (a pool index, its score {@code valueScore})
     * up, no higher than {@code hole}. Returns the heap and its scores.
     *
     * <p>Closed form, no write per step. The sink reads only children of the path, which it has not
     * moved yet, so the path {@code p_0 = hole, p_1 …, p_n} and its values {@code v_1 ≤ … ≤ v_n} (a
     * heap path) come from the heap as it is. The push then stops below the last {@code v_m ≤
     * value}: with {@code j} the number of those, {@code p_k} takes {@code v_k+1} for {@code k <
     * j}, {@code p_j} takes {@code value}, and the rest of the path keeps its values. A heap cell
     * {@code c} can only be {@code p_k} for {@code k = depth(c) − depth(hole)}, the same {@code k}
     * for a whole tree level, so the writes are one slice of the path per level, broadcast.
     */
    private static Value[] adjust(
            HloBuilder b,
            Value heap,
            Value heapScore,
            Value hole,
            Value value,
            Value valueScore,
            Value active,
            int len) {
        long t = HloBuilder.dims(heap)[0];
        int steps = 31 - Integer.numberOfLeadingZeros(Math.max(1, len)); // ≥ the tree's height
        Value cur = b.broadcastInDim(hole, new long[0], t);
        Value size = b.splatLike(cur, len), one = b.splatLike(cur, 1), two = b.splatLike(cur, 2);
        Value minusOne = b.splatLike(cur, -1);
        Value[] path = new Value[steps + 1], pathIndex = new Value[steps + 2];
        Value[] pathScore = new Value[steps + 2];
        path[0] = cur;
        pathIndex[0] = value;
        pathScore[0] = valueScore;
        Value below = b.splatLike(cur, 0); // j: path values ≤ value
        for (int k = 1; k <= steps; k++) {
            // a step: the hole has a child (only the left one when right = len)
            Value right = b.mul(two, b.add(cur, one));
            Value left = b.sub(right, one);
            Value go = b.compare(Cmp.LT, left, size);
            Value rightScore = at(b, heapScore, right, len),
                    leftScore = at(b, heapScore, left, len);
            Value takeLeft =
                    b.or(b.compare(Cmp.GE, right, size), b.compare(Cmp.GT, rightScore, leftScore));
            Value child = b.select(takeLeft, left, right);
            Value childScore = b.select(takeLeft, leftScore, rightScore);
            path[k] = b.select(go, child, minusOne);
            pathIndex[k] = at(b, heap, child, len);
            pathScore[k] = childScore;
            below =
                    b.add(
                            below,
                            b.convert(
                                    b.and(go, b.compare(Cmp.LE, childScore, valueScore)),
                                    IntegerType.I32));
            cur = b.select(go, child, cur);
        }
        pathIndex[steps + 1] = value;
        pathScore[steps + 1] = valueScore;

        // the cell c of row r: k = depth(c) − depth(hole) on the path, if p_k == c
        int[] depth = new int[len];
        for (int c = 0; c < len; c++) {
            depth[c] = 31 - Integer.numberOfLeadingZeros(c + 1);
        }
        Value holeDepth = b.scalar(IntegerType.I32, 0);
        for (int e = 1; e <= steps; e++) {
            holeDepth =
                    b.add(
                            holeDepth,
                            b.convert(
                                    b.compare(
                                            Cmp.GE,
                                            b.addScalar(hole, 1),
                                            b.scalar(IntegerType.I32, 1 << e)),
                                    IntegerType.I32));
        }
        long[] tl = {t, len};
        Value k =
                b.sub(
                        b.broadcastInDim(b.constantI32(depth, len), new long[] {1}, tl),
                        b.broadcastInDim(holeDepth, new long[0], tl));
        Value cell = b.iota(IntegerType.I32, 1, tl);
        Value onPath =
                b.and(
                        b.and(
                                b.compare(Cmp.GE, k, b.splatLike(k, 0)),
                                b.compare(Cmp.LE, k, b.splatLike(k, steps))),
                        b.compare(Cmp.EQ, levels(b, stack(b, path), holeDepth, 0, len), cell));
        onPath = b.and(onPath, b.broadcastInDim(active, new long[] {0}, tl));
        Value j = b.broadcastInDim(below, new long[] {0}, tl);
        // k < j: the child's value (k + 1); k = j: value
        Value shift = b.compare(Cmp.LT, k, j);
        Value write = b.and(onPath, b.compare(Cmp.LE, k, j));
        Value index =
                b.select(
                        shift,
                        levels(b, stack(b, pathIndex), holeDepth, 1, len),
                        b.broadcastInDim(value, new long[] {0}, tl));
        Value score =
                b.select(
                        shift,
                        levels(b, stack(b, pathScore), holeDepth, 1, len),
                        b.broadcastInDim(valueScore, new long[] {0}, tl));
        return new Value[] {b.select(write, index, heap), b.select(write, score, heapScore)};
    }

    /**
     * Each heap cell {@code c} gets column {@code depth(c) − holeDepth + shift} of {@code x [T, n]}
     * (clamped): {@code [T, len]}. One slice per tree level, broadcast over the level's cells.
     */
    private static Value levels(HloBuilder b, Value x, Value holeDepth, int shift, int len) {
        long t = HloBuilder.dims(x)[0];
        int n = Math.toIntExact(HloBuilder.dims(x)[1]);
        Value zero = b.scalar(IntegerType.I32, 0);
        List<Value> parts = new java.util.ArrayList<>();
        for (int d = 0; (1 << d) - 1 < len; d++) {
            long width = Math.min(1L << d, len - ((1L << d) - 1));
            Value column =
                    b.max(
                            b.min(
                                    b.sub(b.scalar(IntegerType.I32, d + shift), holeDepth),
                                    b.scalar(IntegerType.I32, n - 1)),
                            zero);
            Value slice = b.dynamicSlice(x, List.of(zero, column), t, 1);
            parts.add(b.broadcastInDim(b.reshape(slice, t), new long[] {0}, t, width));
        }
        return parts.size() == 1 ? parts.get(0) : b.concatenate(1, parts.toArray(Value[]::new));
    }

    /** {@code [T]} columns side by side: {@code [T, n]}. */
    private static Value stack(HloBuilder b, Value[] columns) {
        long t = HloBuilder.dims(columns[0])[0];
        Value[] wide = new Value[columns.length];
        for (int i = 0; i < columns.length; i++) {
            wide[i] = b.reshape(columns[i], t, 1);
        }
        return b.concatenate(1, wide);
    }

    /**
     * {@code x[r, index[r]]} per row ({@code index} clamped into {@code [0, len)}): {@code [T]}.
     */
    private static Value at(HloBuilder b, Value x, Value index, int len) {
        long t = HloBuilder.dims(x)[0];
        Value clamped = b.max(b.min(index, b.splatLike(index, len - 1)), b.splatLike(index, 0));
        Value flat =
                b.add(b.mul(b.iota(IntegerType.I32, 0, t), b.splatLike(clamped, len)), clamped);
        return b.take(b.reshape(x, t * len), flat);
    }

    private static int[] filled(long n, int value) {
        int[] out = new int[Math.toIntExact(n)];
        java.util.Arrays.fill(out, value);
        return out;
    }
}
