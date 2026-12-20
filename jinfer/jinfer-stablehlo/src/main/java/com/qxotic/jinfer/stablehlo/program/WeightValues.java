package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Linear;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Function;

/**
 * The weights of one entry function: argument values by slot name, each in its storage format
 * ({@link Quant.Format}), dequantized to f32 once, at its first use ({@link #get}). {@link #rows}
 * gathers rows of a stored table before dequantizing them (an embedding reads {@code T} rows, not
 * the whole table), and {@link #experts} does the same for the selected experts of a stack.
 *
 * <p><b>Decode order.</b> A weight's decode depends only on an argument, so a backend may schedule
 * every decode at the start of the function: XLA CPU then holds all the f32 copies at once (about 4
 * bytes per parameter, a 27B does not fit in 125 GB). So a matrix weight (logical rank ≥ 2) is
 * decoded behind an {@code optimization_barrier} with the <i>frontier</i>: the last activation
 * given to {@link #linear} (that projection's own input, for {@code linear}). Its decode cannot
 * start before the frontier is computed, so only about one layer's weights are live in f32. The
 * decode is also made data-dependent on the frontier ({@link #frontierGate}), because IREE drops
 * the barrier's tie. Neither changes any value.
 */
public final class WeightValues {

    private final HloBuilder b;
    private final Map<String, Value> stored;
    private final Function<String, Quant.Format> format;
    private final Map<String, Value> dense = new HashMap<>();
    private final boolean fused;
    private Value frontier;
    private Value gateFrontier, gate;

    /**
     * Bound to true while exporting for a backend that fuses a decode into its contraction when the
     * program is shaped for it (IREE, {@code HloExports.WeightMode.RAW_FUSED}): {@link #linear}
     * then contracts a {@link Quant#hasPlanes} weight through {@link Linear#applyPlanes}, untiled,
     * instead of {@link Linear#applyTiled}. Read when a WeightValues is created.
     */
    public static final ScopedValue<Boolean> FUSED_DECODE = ScopedValue.newInstance();

    public WeightValues(
            HloBuilder b, Map<String, Value> stored, Function<String, Quant.Format> format) {
        this.b = b;
        this.stored = stored;
        this.format = format;
        this.fused = FUSED_DECODE.orElse(false);
    }

    /** Weight {@code name} as f32 of its logical dims. */
    public Value get(String name) {
        Value v = dense.get(name);
        if (v == null) {
            Quant.Format f = format.apply(name);
            Value s = stored(name);
            Value after = null;
            if (frontier != null && Quant.logicalDims(f, s).length >= 2) {
                s = b.optimizationBarrier(s, frontier).get(0);
                after = frontierGate();
            }
            v = Quant.dequant(b, f, s, after);
            dense.put(name, v);
        }
        return v;
    }

    /**
     * {@code x · Wᵀ} for weight {@code name}: a {@code dot_general} on the dequantized weight.
     * (Measured on XLA CPU, {@code QuantXlaBench}: contracting the block form directly, {@link
     * Linear#applyBlocks}, or a fused multiply + reduce are both slower.)
     */
    public Value linear(String name, Value x) {
        frontier = x;
        Value y = tiled(name, x);
        return y != null ? y : Linear.apply(b, x, get(name));
    }

    /**
     * {@link #linear} plus the bias {@code biasName} ({@code [N]}). An exporter with biased
     * projections goes through here, not {@code Linear.apply} on {@link #get}: the input is the
     * frontier that orders the decodes, without it XLA may decode every weight up front.
     */
    public Value linear(String name, Value x, String biasName) {
        frontier = x;
        Value y = tiled(name, x);
        if (y == null) {
            return Linear.apply(b, x, get(name), get(biasName));
        }
        Value bias = get(biasName);
        return b.add(
                y,
                b.broadcastTo(
                        b.convert(bias, HloBuilder.type(y).elementType()), HloBuilder.dims(y)));
    }

    /** The most rows of {@code x} a projection is tiled for ({@link #tiled}). */
    static final long TILED_MAX_ROWS = 8;

    /** Output rows per tile of {@link Linear#applyTiled}, when they divide the output. */
    static final long TILE_ROWS = 32;

    /**
     * {@code x · Wᵀ} through {@link Linear#applyTiled} for a stored (not f32) matrix and an {@code
     * x [T, in]} of at most {@link #TILED_MAX_ROWS} rows; {@code null} otherwise (or when the
     * weight was already decoded for another use). On XLA CPU the dot does not take the decode as
     * its operand: the whole f32 weight is written and read back, a matrix-vector product costing
     * 6× the f32 one (Q4_K 9216×2560: 23.0 ms; f32 3.8 ms); decoding 32 rows at a time keeps each
     * tile in cache, 7.1 ms ({@code QuantXlaBench}). An f32 matrix is read in place, as {@code (W ·
     * xᵀ)ᵀ}.
     */
    private Value tiled(String name, Value x) {
        long[] xd = HloBuilder.dims(x);
        if (xd.length != 2 || xd[0] > TILED_MAX_ROWS || dense.containsKey(name)) {
            return null;
        }
        Quant.Format f = format.apply(name);
        Value s = stored(name);
        long[] logical = Quant.logicalDims(f, s);
        if (logical.length != 2) {
            return null;
        }
        if (f == Quant.Format.F32) {
            // Nothing to decode, so no frontier gate (on XLA CPU its select copies the whole
            // weight every call), and the weight on the left: `x · Wᵀ` makes XLA CPU transpose W
            // first (Qwen4-35B's f32 hyper-connection mixers, 8.5 MB each, 79 per token).
            Value w = b.convert(s, HloBuilder.type(x).elementType());
            return b.transpose(
                    b.dotGeneral(w, x, new long[0], new long[0], new long[] {1}, new long[] {1}),
                    1,
                    0);
        }
        if (fused && Quant.hasPlanes(f)) {
            // The decode runs inside the contraction: no f32 weight, so no frontier barrier and
            // no tiling (IREE: a 4096 × 2048 Q4_K projection 3.12 → 0.41 ms).
            return Linear.applyPlanes(b, x, Quant.planes(b, f, s));
        }
        long tile = TILE_ROWS;
        while (logical[0] % tile != 0) {
            tile /= 2;
        }
        return tile < 8 ? null : Linear.applyTiled(b, x, f, s, tile);
    }

    /** Rows {@code indices} of table {@code name}, as f32. */
    public Value rows(String name, Value indices) {
        return Quant.dequant(b, format.apply(name), b.take(stored(name), indices));
    }

    /**
     * Expert stack {@code name} ({@code [E, ...]}): {@link Moe.Experts#all} is {@link #get}, {@link
     * Moe.Experts#take} gathers the selected experts in the stored form and decodes only those (a
     * decode step reads {@code T·K} experts, not {@code E}). The last {@code take} is reused for
     * the same indices (a fused gate / up stack sliced twice decodes once). No barrier: the indices
     * come from the routing, so the decode cannot start before it.
     */
    public Moe.Experts experts(String name) {
        long count = HloBuilder.dims(stored(name))[0];
        return new Moe.Experts() {
            private Value lastIndices, last;

            @Override
            public long count() {
                return count;
            }

            @Override
            public Value all() {
                return get(name);
            }

            @Override
            public Value take(Value indices) {
                if (indices != lastIndices) {
                    last = rows(name, indices);
                    lastIndices = indices;
                }
                return last;
            }

            @Override
            public Value stored() {
                return WeightValues.this.stored(name);
            }

            @Override
            public Value decode(HloBuilder bb, Value storedRows) {
                return Quant.dequant(bb, format.apply(name), storedRows);
            }

            @Override
            public boolean hasPlanes() {
                return WeightValues.this.fused && Quant.hasPlanes(format.apply(name));
            }

            @Override
            public Value[] planes(HloBuilder bb, Value storedRows) {
                return Quant.planes(bb, format.apply(name), storedRows);
            }
        };
    }

    /**
     * An {@code i1} scalar computed from the frontier, false at run time: {@code frontier[0…0] >
     * MAX_F32} (true only if the activation is +inf, when the output is garbage anyway). {@link
     * Quant#dequant(HloBuilder, Quant.Format, Value, Value)} selects the weight's per-block scales
     * (or a plain weight) against it, a data dependency no compiler can fold. The barrier alone is
     * not enough on IREE: its StableHLO input conversion splits {@code optimization_barrier(w,
     * frontier)} into one {@code util.optimization_barrier} per operand, which drops the tie, and
     * IREE then decodes every weight at the start of the call (Qwen4-35B {@code prefill_32}: 80 f32
     * expert stacks of 1 GiB live at once, a 94 GiB transient peak). One gate per frontier.
     */
    private Value frontierGate() {
        if (gateFrontier != frontier) {
            int rank = HloBuilder.dims(frontier).length;
            Value first = frontier;
            if (rank > 0) {
                long[] limit = new long[rank];
                Arrays.fill(limit, 1);
                first = b.reshape(b.slice(frontier, new long[rank], limit));
            }
            gate =
                    b.compare(
                            HloBuilder.Cmp.GT,
                            b.convert(first, FloatType.F32),
                            b.scalar(FloatType.F32, Float.MAX_VALUE));
            gateFrontier = frontier;
        }
        return gate;
    }

    private Value stored(String name) {
        Value v = stored.get(name);
        if (v == null) {
            throw new IllegalArgumentException("no weight " + name);
        }
        return v;
    }
}
