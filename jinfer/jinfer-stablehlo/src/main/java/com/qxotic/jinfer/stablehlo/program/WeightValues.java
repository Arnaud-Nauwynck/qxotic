package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Linear;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jota.stablehlo.ir.Value;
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
 * barrier orders, it does not change any value.
 */
public final class WeightValues {

    private final HloBuilder b;
    private final Map<String, Value> stored;
    private final Function<String, Quant.Format> format;
    private final Map<String, Value> dense = new HashMap<>();
    private Value frontier;

    public WeightValues(
            HloBuilder b, Map<String, Value> stored, Function<String, Quant.Format> format) {
        this.b = b;
        this.stored = stored;
        this.format = format;
    }

    /** Weight {@code name} as f32 of its logical dims. */
    public Value get(String name) {
        Value v = dense.get(name);
        if (v == null) {
            Quant.Format f = format.apply(name);
            Value s = stored(name);
            if (frontier != null && Quant.logicalDims(f, s).length >= 2) {
                s = b.optimizationBarrier(s, frontier).get(0);
            }
            v = Quant.dequant(b, f, s);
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
        return Linear.apply(b, x, get(name));
    }

    /**
     * {@link #linear} plus the bias {@code biasName} ({@code [N]}). An exporter with biased
     * projections goes through here, not {@code Linear.apply} on {@link #get}: the input is the
     * frontier that orders the decodes, without it XLA may decode every weight up front.
     */
    public Value linear(String name, Value x, String biasName) {
        frontier = x;
        return Linear.apply(b, x, get(name), get(biasName));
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
        };
    }

    private Value stored(String name) {
        Value v = stored.get(name);
        if (v == null) {
            throw new IllegalArgumentException("no weight " + name);
        }
        return v;
    }
}
