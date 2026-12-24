package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.List;

/** Dense projections. Mirrors {@code com.qxotic.jinfer.kernels.MatMul.gemm / gemv}. */
public final class Linear {

    private Linear() {}

    /**
     * Bound to true, {@link #applyTiled} runs a long tile loop as two nested ones: blocks of tiles,
     * each collected in an accumulator of its own. IREE never updates a loop-carried tensor in
     * place: every iteration copies it whole, whatever its layout, so one loop over the 7760 tiles
     * of a 248320-row lm_head copies 7.18 GiB per token, two copy 0.16 GiB. Default false: XLA
     * updates in place and compiles the single loop into one kernel.
     */
    public static final ScopedValue<Boolean> BLOCKED_TILES = ScopedValue.newInstance();

    /** Fewest tiles {@link #BLOCKED_TILES} splits: below, the copied accumulator is small. */
    static final long MIN_BLOCKED_TILES = 256;

    /**
     * {@code y = x · Wᵀ}: {@code x} is {@code [..., in]}, {@code w} is {@code [out, in]} (the GGUF
     * / jinfer weight layout) → {@code [..., out]}. A weight stored in another float type (bf16,
     * f16) is converted to the activation type first.
     */
    public static Value apply(HloBuilder b, Value x, Value w) {
        Value wx = b.convert(w, HloBuilder.type(x).elementType());
        int last = HloBuilder.type(x).rank() - 1;
        return b.dotGeneral(x, wx, new long[0], new long[0], new long[] {last}, new long[] {1});
    }

    /**
     * {@code x · Wᵀ} for a weight decoded in block form ({@code Quant.dequantBlocks}: {@code [out,
     * nb, blockShape...]}): {@code x} ({@code [..., in]}) is reshaped to {@code [..., nb,
     * blockShape...]} and contracted over all those axes, so no reshape of the (large) weight
     * stands between its element-wise decode and the {@code dot_general}.
     */
    public static Value applyBlocks(HloBuilder b, Value x, Value wBlocks) {
        long[] xd = HloBuilder.dims(x);
        long[] wd = HloBuilder.dims(wBlocks);
        int tail = wd.length - 1;
        long[] xs = java.util.Arrays.copyOf(xd, xd.length - 1 + tail);
        System.arraycopy(wd, 1, xs, xd.length - 1, tail);
        long[] lc = new long[tail], rc = new long[tail];
        for (int i = 0; i < tail; i++) {
            lc[i] = xd.length - 1 + i;
            rc[i] = 1 + i;
        }
        return b.dotGeneral(b.reshape(x, xs), wBlocks, new long[0], new long[0], lc, rc);
    }

    /**
     * {@code x · Wᵀ} ({@code x [T, in]}) for a weight given as {@code Quant.planes} ({@code [out,
     * P, 32]} each, {@code n} planes, {@code P = 8·nb / n}, {@code in = 256·nb}): {@code x} viewed
     * as {@code [T, nb, 8/n, n, 32]}, plane {@code h} contracted with its slice {@code h} as a
     * {@code dot_general} batched over the {@code P} groups of 32 and contracted over the 32
     * ({@code [P, out, T]}), the planes added, summed over {@code P} and transposed to {@code [T,
     * out]}. One batch axis and one contracting axis, and no reshape of the plane, is what lets
     * IREE fuse the decode into the contraction (with the mmt4d ukernels off: {@code
     * --iree-llvmcpu-enable-ukernels=none}).
     */
    public static Value applyPlanes(HloBuilder b, Value x, Value... planes) {
        long[] pd = HloBuilder.dims(planes[0]);
        long out = pd[0], groups = pd[1], t = HloBuilder.dims(x)[0];
        // n planes of 32: 8 / n groups of 32 per block (Q4_K: 2 planes, 4 groups; Q6_K: 4, 2)
        int n = planes.length;
        long nb = groups * n / 8, gb = 8 / n;
        Value xv = b.reshape(x, t, nb, gb, n, 32);
        Value sum = null;
        for (int h = 0; h < n; h++) {
            Value xh = b.reshape(b.sliceAxis(xv, 3, h, h + 1), t, groups, 32);
            Value p =
                    b.dotGeneral(
                            planes[h],
                            b.convert(xh, HloBuilder.type(planes[h]).elementType()),
                            new long[] {1},
                            new long[] {1},
                            new long[] {2},
                            new long[] {2}); // [P, out, T]
            sum = sum == null ? p : b.add(sum, p);
        }
        Value y = b.transpose(b.reduceSum(sum, 0), 1, 0); // [T, out]
        return b.convert(y, HloBuilder.type(x).elementType());
    }

    /**
     * {@link #applyPlanes} per batch: {@code a [G, R, in]} against planes {@code [G, out, P, 32]}
     * each (a gathered expert stack's planes), giving {@code [G, out, R]}. Batch {@code G} and
     * group {@code P} are batch axes of one {@code dot_general} per plane, the 32 its contraction.
     */
    public static Value batchedPlanes(HloBuilder b, Value a, Value... planes) {
        long[] pd = HloBuilder.dims(planes[0]);
        long g = pd[0], out = pd[1], groups = pd[2];
        long[] ad = HloBuilder.dims(a);
        long r = ad[1];
        int n = planes.length;
        long nb = groups * n / 8, gb = 8 / n;
        Value av = b.reshape(a, g, r, nb, gb, n, 32);
        Value sum = null;
        for (int h = 0; h < n; h++) {
            Value xh = b.reshape(b.sliceAxis(av, 4, h, h + 1), g, r, groups, 32);
            Value p =
                    b.dotGeneral(
                            planes[h],
                            b.convert(xh, HloBuilder.type(planes[h]).elementType()),
                            new long[] {0, 2},
                            new long[] {0, 2},
                            new long[] {3},
                            new long[] {3}); // [G, P, out, R]
            sum = sum == null ? p : b.add(sum, p);
        }
        Value y = b.reduceSum(sum, 1); // [G, out, R]
        return b.convert(y, HloBuilder.type(a).elementType());
    }

    /** {@code x · Wᵀ + bias}, {@code bias} is {@code [out]}. */
    public static Value apply(HloBuilder b, Value x, Value w, Value bias) {
        Value y = apply(b, x, w);
        return b.add(
                y,
                b.broadcastTo(
                        b.convert(bias, HloBuilder.type(y).elementType()), HloBuilder.dims(y)));
    }

    /**
     * {@code x · Wᵀ} ({@code x [T, in]}) for a weight {@code stored} in format {@code f} ({@code
     * [out, ...]}), decoded {@code tileRows} output rows at a time in a {@code stablehlo.while}:
     * each step slices the stored rows, decodes them (a tile that stays in cache) and multiplies
     * them, instead of writing the whole f32 weight to memory and reading it back ({@code tileRows}
     * must divide {@code out}). The tile is the dot's left operand, contracted on its last axis,
     * and the small {@code [tile, T]} result is transposed into place.
     */
    public static Value applyTiled(
            HloBuilder b, Value x, Quant.Format f, Value stored, long tileRows) {
        long[] sd = HloBuilder.dims(stored);
        long out = sd[0];
        if (out % tileRows != 0) {
            throw new IllegalArgumentException(tileRows + " rows do not divide " + out);
        }
        long block = BLOCKED_TILES.orElse(false) ? blockRows(out, tileRows) : out;
        if (block == out) {
            return tileLoop(b, x, f, stored, tileRows, null, out);
        }
        IntegerType i32 = IntegerType.I32;
        TensorType acc =
                TensorType.of(HloBuilder.type(x).elementType(), HloBuilder.dims(x)[0], out);
        return b.whileLoop(
                        List.of(b.scalar(i32, 0), x, stored, b.constant(acc, 0)),
                        c -> c.b().compare(HloBuilder.Cmp.LT, c.arg(0), c.b().scalar(i32, out)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value r = c.arg(0);
                            Value y = tileLoop(bb, c.arg(1), f, c.arg(2), tileRows, r, block);
                            return List.of(
                                    bb.add(r, bb.scalar(i32, block)),
                                    c.arg(1),
                                    c.arg(2),
                                    bb.dynamicUpdateSlice(
                                            c.arg(3), y, List.of(bb.scalar(i32, 0), r)));
                        })
                .get(3);
    }

    /**
     * Rows per block of {@link #BLOCKED_TILES}: the smallest divisor of the tile count that is at
     * least its square root, in rows; {@code out} (one loop) under {@link #MIN_BLOCKED_TILES}.
     */
    static long blockRows(long out, long tileRows) {
        long tiles = out / tileRows;
        if (tiles < MIN_BLOCKED_TILES) {
            return out;
        }
        long g = (long) Math.ceil(Math.sqrt(tiles));
        while (tiles % g != 0) {
            g++;
        }
        return g * tileRows;
    }

    /** Output rows {@code [from, from + count)} of {@link #applyTiled} ({@code from} null: 0). */
    private static Value tileLoop(
            HloBuilder b,
            Value x,
            Quant.Format f,
            Value stored,
            long tileRows,
            Value from,
            long count) {
        long[] sd = HloBuilder.dims(stored);
        long rows = HloBuilder.dims(x)[0];
        ElementType et = HloBuilder.type(x).elementType();
        IntegerType i32 = IntegerType.I32;
        long[] tileDims = sd.clone();
        tileDims[0] = tileRows;
        List<Value> init = new ArrayList<>();
        init.add(b.scalar(i32, 0));
        init.add(x);
        init.add(stored);
        init.add(b.constant(TensorType.of(et, rows, count), 0));
        if (from != null) {
            init.add(from);
        }
        return b.whileLoop(
                        init,
                        c -> c.b().compare(HloBuilder.Cmp.LT, c.arg(0), c.b().scalar(i32, count)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value r = c.arg(0);
                            Value zero = bb.scalar(i32, 0);
                            List<Value> at = new ArrayList<>();
                            at.add(from == null ? r : bb.add(c.arg(4), r));
                            for (int i = 1; i < sd.length; i++) {
                                at.add(zero);
                            }
                            Value w =
                                    bb.convert(
                                            Quant.dequant(
                                                    bb, f, bb.dynamicSlice(c.arg(2), at, tileDims)),
                                            et);
                            Value xv = c.arg(1);
                            Value y =
                                    bb.transpose(
                                            bb.dotGeneral(
                                                    w,
                                                    xv,
                                                    new long[0],
                                                    new long[0],
                                                    new long[] {1},
                                                    new long[] {1}),
                                            1,
                                            0); // [T, tile]
                            List<Value> next = new ArrayList<>();
                            next.add(bb.add(r, bb.scalar(i32, tileRows)));
                            next.add(xv);
                            next.add(c.arg(2));
                            next.add(bb.dynamicUpdateSlice(c.arg(3), y, List.of(zero, r)));
                            if (from != null) {
                                next.add(c.arg(4));
                            }
                            return next;
                        })
                .get(3);
    }
}
