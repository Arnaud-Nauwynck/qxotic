package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.List;
import java.util.function.UnaryOperator;

/**
 * Mixture of experts with softmax routing. Mirrors {@code Moe.softmaxSelectTopK} (softmax, top-k,
 * renormalized weights) and {@code Moe.dispatch} with a SwiGLU expert ({@code MatMul.gemm} gate /
 * up, {@code Activations.siluMultiplyRows}, {@code MatMul.gemm} down).
 *
 * <p>Expert weights are stacked as in GGUF: {@code gate, up [E, Fe, D]}, {@code down [E, D, Fe]}.
 * Three equivalent forms of the expert step:
 *
 * <ul>
 *   <li>{@link Impl#GATHER}: gathers the {@code K} selected expert matrices of every row ({@code
 *       T·K} matrices read, {@code T·K} expert FFNs computed). Best for decode.
 *   <li>{@link Impl#DENSE}: runs every expert on every row and combines with a {@code [T, E]}
 *       weight matrix that is zero outside the top-k ({@code E} matrices read, {@code T·E} FFNs).
 *       It decodes every expert once per call, so it wins as soon as the gather would decode more
 *       than about half of them.
 *   <li>{@link Impl#LOOP}: a loop over the selected experts, each decoded alone and run on its rows
 *       only (about {@code min(T·K, E)} matrices read, {@code T·K} FFNs). {@link Impl#AUTO} picks
 *       it whenever the stacks allow it.
 * </ul>
 *
 * The kernel sums the experts of a row in expert order, these forms in route order (gather, loop)
 * or as one contraction (dense): results agree up to float rounding.
 *
 * <p>The expert weights are {@link Experts}: the gather form asks only for the selected experts
 * ({@link Experts#take}), so a quantized stack is gathered in its stored form and only those
 * experts are decoded ({@code WeightValues.experts}), not all {@code E} of them.
 */
public final class Moe {

    private Moe() {}

    /** How the selected experts are evaluated. */
    public enum Impl {
        GATHER,
        DENSE,
        /**
         * A loop over the routes sorted by expert, in tiles of at most {@value #LOOP_TILE} routes
         * of one expert: each step decodes that expert alone (its f32 copy stays in cache) and runs
         * it on the tile's rows. About {@code min(T·K, E)} expert decodes and {@code T·K} expert
         * FFNs, the work of the kernel, where the dense form writes {@code E} f32 experts to memory
         * and runs every expert on every row. Needs stacks that can be decoded inside a loop
         * ({@link Experts#stored}) and no biases.
         */
        LOOP,
        /**
         * {@link #LOOP} when the stacks allow it; else {@link #GATHER} when {@code 2·T·K ≤ E}, else
         * {@link #DENSE}. The gather's cost grows with {@code T·K} (one expert decoded per route),
         * the dense form's barely with {@code T} (every expert decoded once). One prefill call on
         * jaxlib (raw weights, 12-08, after the dense dots took the weights first), the forms cross
         * at {@code T·K ≈ 0.57E} (gpt-oss-20b, 32 experts top 4), {@code 0.75E} (Mellum, 64 top 8),
         * {@code 0.76E} (Nemotron-3-Nano, 128 top 6) and {@code 0.68E} (Qwen3.5-35B-A3B, 256 top
         * 8): e.g. Qwen3.5 at {@code T·K = E/4} 8.1 s gather against 20.3 s dense, at {@code T·K =
         * E} 28.7 s against 19.4 s. XLA through the bazel-built PJRT plugin (the Java backend's)
         * gives the same times within ~5%; IREE (llvm-cpu) is slower in both forms and crosses a
         * little later, at {@code T·K ≈ 0.73–0.92E}, so the rule picks the faster form on all three
         * in the 48 cases measured (4 models, {@code T} = 8, 32, 64, 128).
         *
         * <p>The loop beats both where measured: Qwen4-35B-A3B Q4_K_M (256 experts top 8) on XLA
         * CPU (bazel plugin, 8 cores, 12-15), {@code prefill_32} 20.0 s dense against 7.5 s looped;
         * decode (with tiled projections) 1.93 s a token gathered against 1.76 s looped.
         */
        AUTO
    }

    /** Rows per step of {@link Impl#LOOP}: one expert's routes, at most this many at a time. */
    public static final int LOOP_TILE = 4;

    /**
     * Tiles per step of {@link Impl#LOOP} (tests change it). Qwen4-35B {@code prefill_32} on XLA
     * CPU (12-15): 1 tile 7.5 s, 2 tiles 7.4 s, 4 tiles 8.4 s, 8 tiles 8.5 s a call: the step is
     * bound by the experts' decode, which several tiles do not speed up.
     */
    static int LOOP_GROUP = 1;

    /**
     * The top-k routes of every row: {@code weights [T, K]} f32 (sum 1), {@code experts [T, K]}
     * i32.
     */
    public record Routing(Value weights, Value experts) {}

    /**
     * A stack of expert weights {@code [E, ...]}, as f32: all of them ({@link #all}, the dense
     * form), or those at some indices ({@link #take}, the gather form).
     */
    public interface Experts {

        /** {@code E}. */
        long count();

        /** Every expert, {@code [E, ...]}. */
        Value all();

        /**
         * The stack in its stored form ({@code [E, ...]}, e.g. quantized blocks), for {@link
         * Impl#LOOP} to carry into its loop and {@link #decode} there; {@code null} when it has
         * none (a {@link #map}ped stack, whose map builds on the outer builder).
         */
        default Value stored() {
            return null;
        }

        /**
         * {@code storedRows}, rows of {@link #stored} (gathered there), as f32, built with {@code
         * b} (e.g. a loop body's builder).
         */
        default Value decode(HloBuilder b, Value storedRows) {
            throw new UnsupportedOperationException("no stored form");
        }

        /**
         * Whether {@link #planes} is the decode fused into the contraction ({@code Quant#planes}):
         * the loop then contracts the planes of the stored rows, with no f32 expert.
         */
        default boolean hasPlanes() {
            return false;
        }

        /** The planes ({@code Quant#planes}) of {@code storedRows}; see {@link #hasPlanes}. */
        default Value[] planes(HloBuilder b, Value storedRows) {
            throw new UnsupportedOperationException("no planes form");
        }

        /** The experts at {@code indices [N]} i32, {@code [N, ...]}. */
        Value take(Value indices);

        /**
         * {@code f} applied to each form, for a map that keeps the expert axis first (e.g. a slice
         * of axis 1 of a fused gate / up stack).
         */
        default Experts map(UnaryOperator<Value> f) {
            Experts base = this;
            return new Experts() {
                @Override
                public long count() {
                    return base.count();
                }

                @Override
                public Value all() {
                    return f.apply(base.all());
                }

                @Override
                public Value take(Value indices) {
                    return f.apply(base.take(indices));
                }
            };
        }

        /** An already decoded stack: {@link #take} gathers from it. */
        static Experts of(HloBuilder b, Value stacked) {
            return new Experts() {
                @Override
                public long count() {
                    return HloBuilder.dims(stacked)[0];
                }

                @Override
                public Value all() {
                    return stacked;
                }

                @Override
                public Value take(Value indices) {
                    return b.take(stacked, indices);
                }

                @Override
                public Value stored() {
                    return stacked;
                }

                @Override
                public Value decode(HloBuilder bb, Value storedRows) {
                    return f32(bb, storedRows);
                }
            };
        }
    }

    /** Softmax over the last axis (max-subtracted, as {@code Ops.softmaxInPlace}). */
    public static Value softmax(HloBuilder b, Value x) {
        long[] d = HloBuilder.dims(x);
        int last = d.length - 1;
        long[] map = new long[last];
        for (int i = 0; i < last; i++) {
            map[i] = i;
        }
        Value m = b.broadcastInDim(b.reduceMax(x, last), map, d);
        Value e = b.exp(b.sub(x, m));
        return b.div(e, b.broadcastInDim(b.reduceSum(e, last), map, d));
    }

    /**
     * {@code Moe.softmaxSelectTopK}: router logits {@code x · routerᵀ} ({@code router [E, D]}),
     * softmax, the {@code k} largest (ties: lowest expert first), weights renormalized to sum 1.
     */
    public static Routing route(HloBuilder b, Value x, Value router, int k) {
        Value probs = softmax(b, Linear.apply(b, x, router));
        HloBuilder.TopK top = b.topK(probs, k);
        long[] d = HloBuilder.dims(top.values());
        Value sum = b.broadcastInDim(b.reduceSum(top.values(), 1), new long[] {0}, d);
        return new Routing(b.div(top.values(), sum), top.indices());
    }

    /**
     * Sigmoid routing with a selection-only bias ({@code Laguna}, DeepSeek-V3 style): {@code p =
     * sigmoid(x · routerᵀ)}, the top {@code k} experts of {@code p + selectionBias} (ties to the
     * lower index), their weights taken from {@code p} (not biased) and renormalized to sum 1
     * ({@code Moe.selectTopK(selection, weights, …)} + {@code Moe.normalizeTopP}).
     */
    public static Routing routeSigmoid(
            HloBuilder b, Value x, Value router, Value selectionBias, int k) {
        return routeProbs(b, b.logistic(Linear.apply(b, x, router)), selectionBias, k);
    }

    /**
     * Top-k of gating probabilities {@code probs [T, E]} (softmax or sigmoid of the router logits),
     * chosen on {@code probs + selectionBias} ({@code [E]}, {@code null} for none; ties to the
     * lower index), weighted by the unbiased {@code probs}, renormalized to sum 1 ({@code
     * Moe.selectTopK(selection, weights, …)} + {@code Moe.normalizeTopP}).
     */
    public static Routing routeProbs(HloBuilder b, Value probs, Value selectionBias, int k) {
        Routing r = selectProbs(b, probs, selectionBias, k);
        Value w = r.weights();
        Value sum = b.broadcastInDim(b.reduceSum(w, 1), new long[] {0}, HloBuilder.dims(w));
        return new Routing(b.div(w, sum), r.experts());
    }

    /**
     * {@link #routeProbs} without the renormalization: the selected experts' unbiased {@code
     * probs}, as {@code Moe.selectTopK(selection, weights, …)} leaves them.
     */
    public static Routing selectProbs(HloBuilder b, Value probs, Value selectionBias, int k) {
        if (selectionBias == null) {
            HloBuilder.TopK top = b.topK(probs, k);
            return new Routing(top.values(), top.indices());
        }
        long[] pd = HloBuilder.dims(probs);
        long rows = pd[0], experts = pd[1];
        Value selection =
                b.add(
                        probs,
                        b.broadcastInDim(
                                b.convert(selectionBias, FloatType.F32), new long[] {1}, pd));
        HloBuilder.TopK top = b.topK(selection, k);
        return new Routing(pick(b, probs, top.indices()), top.indices());
    }

    /**
     * {@code probs[t, experts[t, j]]}: {@code probs [T, E]}, {@code experts [T, K]} → {@code [T,
     * K]}.
     */
    private static Value pick(HloBuilder b, Value probs, Value experts) {
        long[] pd = HloBuilder.dims(probs);
        long k = HloBuilder.dims(experts)[1];
        long[] tke = {pd[0], k, pd[1]};
        Value hit =
                b.compare(
                        HloBuilder.Cmp.EQ,
                        b.broadcastInDim(experts, new long[] {0, 1}, tke),
                        b.iota(HloBuilder.type(experts).elementType(), 2, tke));
        Value p = b.broadcastInDim(probs, new long[] {0, 2}, tke);
        return b.reduceSum(b.select(hit, p, b.splatLike(p, 0)), 2);
    }

    /**
     * Grouped top-k ({@code Moe.selectTopKGrouped}, DeepSeek-V3 / BailingMoE3): the {@code E}
     * experts form {@code groups} contiguous groups; a group scores the sum of its two largest
     * {@code probs + selectionBias}; the {@code groupsUsed} best groups (ties to the lower index)
     * stay, and the top {@code k} experts of {@code probs + selectionBias} inside them are chosen
     * (ties to the lower index), weighted by the unbiased {@code probs}, not renormalized. {@code
     * selectionBias [E]}, {@code null}: none.
     */
    public static Routing selectGrouped(
            HloBuilder b, Value probs, Value selectionBias, int k, int groups, int groupsUsed) {
        long[] pd = HloBuilder.dims(probs);
        long rows = pd[0], experts = pd[1], per = experts / groups;
        if (experts % groups != 0 || groupsUsed < 1 || groupsUsed > groups) {
            throw new IllegalArgumentException(
                    experts + " experts in " + groups + " groups, " + groupsUsed + " used");
        }
        Value sel =
                selectionBias == null
                        ? probs
                        : b.add(
                                probs,
                                b.broadcastInDim(
                                        b.convert(selectionBias, FloatType.F32),
                                        new long[] {1},
                                        pd));
        Value score;
        if (per >= 2) {
            Value top2 = b.topK(b.reshape(sel, rows, groups, per), 2).values();
            Value first = b.reshape(b.sliceAxis(top2, 2, 0, 1), rows, groups);
            Value second = b.reshape(b.sliceAxis(top2, 2, 1, 2), rows, groups);
            score = b.add(first, second);
        } else { // the kernel's runner-up stays −∞: every group scores −∞, the lowest win
            score =
                    b.constant(
                            TensorType.of(FloatType.F32, rows, groups), Double.NEGATIVE_INFINITY);
        }
        Value chosen = b.topK(score, groupsUsed).indices(); // [T, Gu]
        long[] tug = {rows, groupsUsed, groups};
        Value hit =
                b.compare(
                        HloBuilder.Cmp.EQ,
                        b.broadcastInDim(chosen, new long[] {0, 1}, tug),
                        b.iota(HloBuilder.type(chosen).elementType(), 2, tug));
        TensorType f = TensorType.of(FloatType.F32, tug);
        Value kept = b.reduceMax(b.select(hit, b.constant(f, 1), b.constant(f, 0)), 1); // [T, G]
        Value keep =
                b.compare(
                        HloBuilder.Cmp.GT,
                        b.reshape(
                                b.broadcastInDim(kept, new long[] {0, 1}, rows, groups, per),
                                rows,
                                experts),
                        b.splatLike(sel, 0));
        Value masked = b.select(keep, sel, b.splatLike(sel, Double.NEGATIVE_INFINITY));
        Value idx = b.topK(masked, k).indices();
        return new Routing(pick(b, probs, idx), idx);
    }

    /**
     * gpt-oss routing: the {@code k} largest of {@code logits [T, E]} (ties to the lower index),
     * weights the softmax over those {@code k} logits ({@code Moe.selectTopK} on raw logits, then a
     * softmax of the selected ones).
     */
    public static Routing routeTopKSoftmax(HloBuilder b, Value logits, int k) {
        HloBuilder.TopK top = b.topK(logits, k);
        return new Routing(softmax(b, top.values()), top.indices());
    }

    /** The gated activation of an expert's FFN: {@code h = act(gate · x, up · x)}. */
    @FunctionalInterface
    public interface Gated {
        Value apply(HloBuilder b, Value gate, Value up);
    }

    /**
     * Ungated experts ({@code gate == null} in {@link #experts}): {@code max(0, u)²}, Nemotron-H's
     * {@code Activations.reluSqr} on the up projection ({@code g} is {@code null}).
     */
    public static final Gated RELU_SQR =
            (b, g, u) -> {
                Value r = b.max(u, b.splatLike(u, 0));
                return b.mul(r, r);
            };

    /** {@code gelu(g) · u} ({@code Activations.geluMultiply}, Gemma 4's experts). */
    public static final Gated GEGLU = Activations::geluMultiply;

    /** {@code silu(g) · u} ({@code Activations.siluMultiplyRows}). */
    public static final Gated SWIGLU = (b, g, u) -> b.mul(b.silu(g), u);

    /**
     * {@code silu(min(g, c)) · clamp(u, −c, c)}: Maple's experts ({@code Ops.clampInPlace(gate, −∞,
     * c)}, {@code Ops.clampInPlace(up, −c, c)}, then SwiGLU).
     */
    public static Gated clampedSwiglu(float c) {
        return (b, g, u) -> {
            Value hi = b.splatLike(g, c);
            Value gc = b.min(g, hi);
            Value uc = b.min(b.max(u, b.splatLike(u, -c)), hi);
            return b.mul(b.silu(gc), uc);
        };
    }

    /**
     * {@code min(silu(g), c) · clamp(u, −c, c)}: BailingMoE3's clamped SwiGLU ({@code
     * Ops.siluInPlace}, then {@code Ops.clampInPlace(gate, −∞, c)} and {@code clampInPlace(up, −c,
     * c)}): the clamp follows the SiLU, unlike {@link #clampedSwiglu}.
     */
    public static Gated siluClamped(float c) {
        return (b, g, u) -> {
            Value hi = b.splatLike(g, c);
            Value uc = b.min(b.max(u, b.splatLike(u, -c)), hi);
            return b.mul(b.min(b.silu(g), hi), uc);
        };
    }

    /**
     * gpt-oss's experts ({@code Activations.clampedSwigluMultiply}): {@code x = min(g, limit)},
     * {@code y = clamp(u, −limit, limit)}, {@code x · sigmoid(1.702 x) · (y + 1)}, the sigmoid
     * written as the kernel does, {@code 0.5 (1 + tanh(0.851 x))}.
     */
    public static Gated swigluOss(float limit) {
        return (b, g, u) -> {
            Value x = b.min(g, b.splatLike(g, limit));
            Value y = b.min(b.max(u, b.splatLike(u, -limit)), b.splatLike(u, limit));
            Value sig = b.mulScalar(b.addScalar(b.tanh(b.mulScalar(x, 0.851f)), 1.0), 0.5f);
            return b.mul(b.mul(x, sig), b.addScalar(y, 1.0));
        };
    }

    /**
     * Per-expert biases added to the gate, up and down projections ({@code gate, up [E, Fe]},
     * {@code down [E, D]}), as gpt-oss's {@code Ops.addRowBiasInPlace} on each expert's rows.
     */
    public record Biases(Value gate, Value up, Value down) {}

    /**
     * {@code Σ_k weights[t,k] · swiglu_{experts[t,k]}(x[t])} for {@code x [T, D]} → {@code [T, D]}.
     */
    public static Value experts(
            HloBuilder b, Impl impl, Value x, Routing r, Value gate, Value up, Value down) {
        return experts(b, impl, x, r, gate, up, down, SWIGLU);
    }

    /** {@link #experts} with another gated activation. */
    public static Value experts(
            HloBuilder b,
            Impl impl,
            Value x,
            Routing r,
            Value gate,
            Value up,
            Value down,
            Gated act) {
        return experts(b, impl, x, r, gate, up, down, act, null);
    }

    /**
     * {@link #experts} with per-expert {@code biases} ({@code null}: none). {@code gate == null}:
     * ungated experts, {@code act} receives a {@code null} gate (e.g. {@link #RELU_SQR}).
     */
    public static Value experts(
            HloBuilder b,
            Impl impl,
            Value x,
            Routing r,
            Value gate,
            Value up,
            Value down,
            Gated act,
            Biases biases) {
        return experts(
                b,
                impl,
                x,
                r,
                gate == null ? null : Experts.of(b, gate),
                Experts.of(b, up),
                Experts.of(b, down),
                act,
                biases);
    }

    /** {@link #experts} on {@link Experts} stacks, SwiGLU. */
    public static Value experts(
            HloBuilder b, Impl impl, Value x, Routing r, Experts gate, Experts up, Experts down) {
        return experts(b, impl, x, r, gate, up, down, SWIGLU, null);
    }

    /** {@link #experts} on {@link Experts} stacks, with another gated activation. */
    public static Value experts(
            HloBuilder b,
            Impl impl,
            Value x,
            Routing r,
            Experts gate,
            Experts up,
            Experts down,
            Gated act) {
        return experts(b, impl, x, r, gate, up, down, act, null);
    }

    /**
     * {@link #experts} on {@link Experts} stacks: the gather form reads only the selected experts
     * ({@link Experts#take}), the dense form all of them.
     */
    public static Value experts(
            HloBuilder b,
            Impl impl,
            Value x,
            Routing r,
            Experts gate,
            Experts up,
            Experts down,
            Gated act,
            Biases biases) {
        long[] xd = HloBuilder.dims(x);
        long[] rd = HloBuilder.dims(r.experts());
        long rows = xd[0], dim = xd[1], k = rd[1], experts = up.count();
        if (impl == Impl.AUTO) {
            impl =
                    loopable(gate, up, down, biases)
                            ? Impl.LOOP
                            : 2 * rows * k <= experts ? Impl.GATHER : Impl.DENSE;
        }
        if (impl == Impl.LOOP) {
            if (!loopable(gate, up, down, biases)) {
                throw new IllegalArgumentException(
                        "Moe.Impl.LOOP needs stored expert stacks and no biases");
            }
            return looped(b, x, r, gate, up, down, rows, k, act, LOOP_GROUP);
        }
        return impl == Impl.GATHER
                ? gathered(b, x, r, gate, up, down, rows, dim, k, act, biases)
                : dense(
                        b,
                        x,
                        r,
                        gate == null ? null : gate.all(),
                        up.all(),
                        down.all(),
                        experts,
                        act,
                        biases);
    }

    private static boolean loopable(Experts gate, Experts up, Experts down, Biases biases) {
        return biases == null
                && up.stored() != null
                && down.stored() != null
                && (gate == null || gate.stored() != null);
    }

    private static Value gathered(
            HloBuilder b,
            Value x,
            Routing r,
            Experts gate,
            Experts up,
            Experts down,
            long rows,
            long dim,
            long k,
            Gated act,
            Biases biases) {
        Value idx = b.reshape(r.experts(), rows * k);
        // one row per route: [T·K, D]
        Value xk = b.reshape(b.broadcastInDim(x, new long[] {0, 2}, rows, k, dim), rows * k, dim);
        long[] batch = {0};
        Value g =
                gate == null
                        ? null
                        : b.dotGeneral(
                                xk,
                                f32(b, gate.take(idx)),
                                batch,
                                batch,
                                new long[] {1},
                                new long[] {2});
        Value u =
                b.dotGeneral(
                        xk, f32(b, up.take(idx)), batch, batch, new long[] {1}, new long[] {2});
        if (biases != null) {
            g = b.add(g, f32(b, b.take(biases.gate(), idx)));
            u = b.add(u, f32(b, b.take(biases.up(), idx)));
        }
        Value h = act.apply(b, g, u); // [T·K, Fe]
        Value o =
                b.dotGeneral(
                        h, f32(b, down.take(idx)), batch, batch, new long[] {1}, new long[] {2});
        if (biases != null) {
            o = b.add(o, f32(b, b.take(biases.down(), idx)));
        }
        // Σ_k w[t,k] · o[t,k,:]
        return b.dotGeneral(
                r.weights(),
                b.reshape(o, rows, k, dim),
                batch,
                batch,
                new long[] {1},
                new long[] {1});
    }

    /**
     * {@link Impl#LOOP}. The {@code N = T·K} routes are sorted by expert (stable: by row within an
     * expert); a route starts a tile when its rank among its expert's routes is a multiple of
     * {@link #LOOP_TILE}; the tile starts are compacted (sort) and the loop runs over them, {@code
     * group} tiles a step. A step reads the tiles' experts, decodes them, gathers the tiles' rows
     * of {@code x} (a tile shorter than {@link #LOOP_TILE}, or past the last tile, has weight 0
     * there) and adds the weighted outputs to their rows. The weights are the dots' left operands,
     * contracted on their last axis (see {@link #dense}).
     */
    private static Value looped(
            HloBuilder b,
            Value x,
            Routing r,
            Experts gate,
            Experts up,
            Experts down,
            long rows,
            long k,
            Gated act,
            int group) {
        long n = rows * k;
        int tile = LOOP_TILE;
        IntegerType i32 = IntegerType.I32;
        Value e = b.convert(b.reshape(r.experts(), n), i32);
        Value t = b.reshape(b.iota(i32, 0, rows, k), n);
        List<Value> sorted = b.sortAscending(e, t, b.reshape(r.weights(), n));
        Value se = sorted.get(0), st = sorted.get(1), sw = sorted.get(2);
        // rank of route i among its expert's routes: i − #{j : se[j] < se[i]}
        long[] nn = {n, n};
        Value before =
                b.compare(
                        HloBuilder.Cmp.LT,
                        b.broadcastInDim(se, new long[] {1}, nn),
                        b.broadcastInDim(se, new long[] {0}, nn));
        Value runStart = b.reduceSum(ones(b, before), 1);
        Value index = b.iota(i32, 0, n);
        Value starts =
                b.compare(
                        HloBuilder.Cmp.EQ,
                        b.remainder(
                                b.sub(index, runStart), b.constant(TensorType.of(i32, n), tile)),
                        b.constant(TensorType.of(i32, n), 0));
        Value tiles = b.reduceSum(ones(b, starts), 0);
        // tile starts first, in order, then n (an empty tile); group more so a step can read past
        Value tileStart =
                b.concatenate(
                        0,
                        b.sortAscending(
                                        b.select(
                                                starts,
                                                index,
                                                b.constant(TensorType.of(i32, n), n)))
                                .get(0),
                        b.constant(TensorType.of(i32, group), n));
        Value tileEnd =
                b.concatenate(
                        0,
                        b.sliceAxis(tileStart, 0, 1, n + group),
                        b.constant(TensorType.of(i32, 1), n));
        // padded so the last tile's rows stay in range
        Value rowsPadded = b.concatenate(0, st, b.constant(TensorType.of(i32, tile), 0));
        Value weightsPadded =
                b.concatenate(
                        0, sw, b.constant(HloBuilder.type(sw).withShape(new long[] {tile}), 0));
        List<Value> init =
                new ArrayList<>(
                        List.of(
                                b.scalar(i32, 0),
                                tiles,
                                tileStart,
                                tileEnd,
                                se,
                                rowsPadded,
                                weightsPadded,
                                x,
                                b.splatLike(x, 0),
                                up.stored(),
                                down.stored()));
        if (gate != null) {
            init.add(gate.stored());
        }
        List<Value> result =
                b.whileLoop(
                        init,
                        c -> c.b().compare(HloBuilder.Cmp.LT, c.arg(0), c.arg(1)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value j = c.arg(0);
                            long[] gr = {group, tile};
                            Value s = bb.dynamicSlice(c.arg(2), List.of(j), group); // [G]
                            Value end = bb.dynamicSlice(c.arg(3), List.of(j), group);
                            Value expert = bb.take(c.arg(4), s); // past n: clamped, weight 0
                            Value at =
                                    bb.reshape(
                                            bb.add(
                                                    bb.broadcastInDim(s, new long[] {0}, gr),
                                                    bb.iota(i32, 1, gr)),
                                            group * tile);
                            Value tileRows = bb.take(c.arg(5), at); // [G·R]
                            Value w = bb.take(c.arg(6), at);
                            Value valid =
                                    bb.compare(
                                            HloBuilder.Cmp.LT,
                                            bb.iota(i32, 1, gr),
                                            bb.broadcastInDim(bb.sub(end, s), new long[] {0}, gr));
                            Value xv = c.arg(7);
                            long[] xd = HloBuilder.dims(xv);
                            Value xr = bb.reshape(bb.take(xv, tileRows), group, tile, xd[1]);
                            Value u = project(bb, up, c.arg(9), expert, xr);
                            Value g =
                                    gate == null ? null : project(bb, gate, c.arg(11), expert, xr);
                            Value h = act.apply(bb, g, u); // [G, Fe, R]
                            Value o = projectDown(bb, down, c.arg(10), expert, h); // [G, D, R]
                            long[] grt = {group, tile, xd[0]};
                            Value hit =
                                    bb.and(
                                            bb.compare(
                                                    HloBuilder.Cmp.EQ,
                                                    bb.broadcastInDim(
                                                            bb.reshape(tileRows, gr),
                                                            new long[] {0, 1},
                                                            grt),
                                                    bb.iota(i32, 2, grt)),
                                            bb.broadcastInDim(valid, new long[] {0, 1}, grt));
                            Value wb = bb.broadcastInDim(bb.reshape(w, gr), new long[] {0, 1}, grt);
                            Value combine = bb.select(hit, wb, bb.splatLike(wb, 0)); // [G, R, T]
                            Value delta =
                                    bb.dotGeneral(
                                            combine,
                                            o,
                                            new long[0],
                                            new long[0],
                                            new long[] {0, 1},
                                            new long[] {0, 2}); // [T, D]
                            List<Value> next = new ArrayList<>(c.args());
                            next.set(0, bb.add(j, bb.scalar(i32, group)));
                            next.set(8, bb.add(c.arg(8), delta));
                            return next;
                        });
        return result.get(8);
    }

    /** 1 where {@code p}, else 0, as i32. */
    private static Value ones(HloBuilder b, Value p) {
        TensorType t = TensorType.of(IntegerType.I32, HloBuilder.dims(p));
        return b.select(p, b.constant(t, 1), b.constant(t, 0));
    }

    /** {@code w · aᵀ} per expert: {@code w [G, F, D]}, {@code a [G, R, D]} → {@code [G, F, R]}. */
    private static Value expertDot(HloBuilder b, Value w, Value a) {
        return b.dotGeneral(w, a, new long[] {0}, new long[] {0}, new long[] {2}, new long[] {2});
    }

    /**
     * The experts {@code expert} [G] of stack {@code stack} (its stored form) times {@code xr [G,
     * R, D]}: {@code [G, F, R]}, decoded to f32 or contracted as planes.
     */
    private static Value project(HloBuilder b, Experts e, Value stack, Value expert, Value xr) {
        Value rows = b.take(stack, expert);
        return e.hasPlanes()
                ? Linear.batchedPlanes(b, xr, e.planes(b, rows))
                : expertDot(b, e.decode(b, rows), xr);
    }

    /** As {@link #project} for the down stack, on {@code h [G, Fe, R]}: {@code [G, D, R]}. */
    private static Value projectDown(HloBuilder b, Experts e, Value stack, Value expert, Value h) {
        Value rows = b.take(stack, expert);
        if (e.hasPlanes()) {
            return Linear.batchedPlanes(b, b.transpose(h, 0, 2, 1), e.planes(b, rows));
        }
        // [G, D, Fe] · [G, Fe, R] → [G, D, R]
        return b.dotGeneral(
                e.decode(b, rows),
                h,
                new long[] {0},
                new long[] {0},
                new long[] {2},
                new long[] {1});
    }

    private static Value dense(
            HloBuilder b,
            Value x,
            Routing r,
            Value gate,
            Value up,
            Value down,
            long experts,
            Gated act,
            Biases biases) {
        long[] rd = HloBuilder.dims(r.experts());
        long rows = rd[0], k = rd[1];
        // combine[t,e] = Σ_k (experts[t,k] == e) · weights[t,k]
        long[] tke = {rows, k, experts};
        Value hit =
                b.compare(
                        HloBuilder.Cmp.EQ,
                        b.broadcastInDim(r.experts(), new long[] {0, 1}, tke),
                        b.iota(HloBuilder.type(r.experts()).elementType(), 2, tke));
        Value w = b.broadcastInDim(r.weights(), new long[] {0, 1}, tke);
        Value combine = b.reduceSum(b.select(hit, w, b.splatLike(w, 0)), 1); // [T, E]
        // The weight stack is the dot's left operand, contracted on its last (contiguous) axis, and
        // the small result is transposed. With x on the left, XLA CPU fuses each expert decode with
        // a transpose of the whole stack to [D, E·Fe] (writes strided by E·Fe): gpt-oss-20b, one
        // stack [32, 2880, 2880], 1.27 s against 0.27 s this way.
        long[] none = {};
        Value g =
                gate == null
                        ? null
                        : b.transpose(
                                b.dotGeneral(
                                        f32(b, gate),
                                        x,
                                        none,
                                        none,
                                        new long[] {2},
                                        new long[] {1}),
                                2,
                                0,
                                1);
        Value u =
                b.transpose(
                        b.dotGeneral(f32(b, up), x, none, none, new long[] {2}, new long[] {1}),
                        2,
                        0,
                        1); // [T, E, Fe]
        if (biases != null) {
            long[] gd = HloBuilder.dims(u);
            g = b.add(g, b.broadcastInDim(f32(b, biases.gate()), new long[] {1, 2}, gd));
            u = b.add(u, b.broadcastInDim(f32(b, biases.up()), new long[] {1, 2}, gd));
        }
        Value h = act.apply(b, g, u); // [T, E, Fe]
        // [E, D, T] (weights on the left, as above), then [E, T, D]
        Value o =
                b.transpose(
                        b.dotGeneral(
                                f32(b, down),
                                h,
                                new long[] {0},
                                new long[] {1},
                                new long[] {2},
                                new long[] {2}),
                        0,
                        2,
                        1);
        if (biases != null) {
            o =
                    b.add(
                            o,
                            b.broadcastInDim(
                                    f32(b, biases.down()), new long[] {0, 2}, HloBuilder.dims(o)));
        }
        // o [E, T, D]; Σ_e combine[t,e] · o[e,t,:]
        return b.dotGeneral(
                combine, o, new long[] {0}, new long[] {1}, new long[] {1}, new long[] {0});
    }

    /**
     * The shared expert of Qwen-style MoE: {@code sigmoid(x · inputGate) · swiglu(x)}, {@code
     * inputGate [D]} gives one scalar per row.
     */
    public static Value sharedExpert(
            HloBuilder b, Value x, Value gate, Value up, Value down, Value inputGate) {
        return gateShared(b, x, Ffn.swiglu(b, x, gate, up, down), inputGate);
    }

    /**
     * The shared expert's output {@code y} (its swiglu, projected by the caller) scaled by {@code
     * sigmoid(x · inputGate)}, one scalar per row of {@code x}.
     */
    public static Value gateShared(HloBuilder b, Value x, Value y, Value inputGate) {
        Value s =
                b.logistic(
                        b.dotGeneral(
                                x,
                                f32(b, inputGate),
                                new long[0],
                                new long[0],
                                new long[] {1},
                                new long[] {0}));
        return b.mul(y, b.broadcastInDim(s, new long[] {0}, HloBuilder.dims(y)));
    }

    private static Value f32(HloBuilder b, Value w) {
        return b.convert(w, FloatType.F32);
    }
}
