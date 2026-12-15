package com.qxotic.jinfer.stablehlo.build;

import com.qxotic.jota.stablehlo.attr.BoolAttr;
import com.qxotic.jota.stablehlo.attr.DenseArrayAttr;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.attr.DotDimensionNumbers;
import com.qxotic.jota.stablehlo.attr.EnumAttr;
import com.qxotic.jota.stablehlo.attr.GatherDimensionNumbers;
import com.qxotic.jota.stablehlo.attr.IntegerAttr;
import com.qxotic.jota.stablehlo.attr.NamedAttribute;
import com.qxotic.jota.stablehlo.attr.SymbolRefAttr;
import com.qxotic.jota.stablehlo.ir.Block;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Region;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.stablehlo.type.Type;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

/**
 * Appends StableHLO operations to a {@link Block} and returns their results. Every method computes
 * its result type and checks its operands eagerly, so a shape bug fails at the call that makes it,
 * with the shapes in the message, rather than later in the verifier.
 *
 * <p>Only statically shaped {@link TensorType} values are supported.
 */
public final class HloBuilder {

    /** Comparison directions of {@code stablehlo.compare}. */
    public enum Cmp {
        EQ,
        NE,
        LT,
        LE,
        GT,
        GE
    }

    /** Values and indices of {@link #topK}. */
    public record TopK(Value values, Value indices) {}

    private final Block block;

    public HloBuilder(Block block) {
        this.block = block;
    }

    public Block block() {
        return block;
    }

    /** The tensor type of {@code v}. */
    public static TensorType type(Value v) {
        if (!(v.type() instanceof TensorType t)) {
            throw new IllegalArgumentException("not a tensor: " + v.type());
        }
        return t;
    }

    /** The dims of {@code v}. */
    public static long[] dims(Value v) {
        return type(v).dims();
    }

    // ============================================================ raw emission

    /** Appends {@code name(operands) {props}} with the given result types. */
    public Operation emit(
            String name,
            List<Value> operands,
            List<? extends Type> results,
            List<NamedAttribute> props,
            List<Region> regions) {
        Operation op =
                Operation.create(
                        name,
                        List.copyOf(operands),
                        List.copyOf(results),
                        List.copyOf(props),
                        List.of(),
                        List.copyOf(regions));
        block.addOperation(op);
        return op;
    }

    private Value emit1(String name, List<Value> operands, Type result, NamedAttribute... props) {
        return emit(name, operands, List.of(result), List.of(props), List.of()).result(0);
    }

    /**
     * {@code stablehlo.optimization_barrier}: the values unchanged, but computed before (and not
     * fused into) any use — e.g. per-block scales a backend would otherwise recompute per element.
     */
    public List<Value> optimizationBarrier(Value... values) {
        List<Type> types = new java.util.ArrayList<>();
        for (Value v : values) {
            types.add(type(v));
        }
        return emit("stablehlo.optimization_barrier", List.of(values), types, List.of(), List.of())
                .results();
    }

    // ============================================================ constants

    /** A splat constant of {@code type} with every element {@code value}. */
    public Value constant(TensorType type, double value) {
        return emit1(
                "stablehlo.constant",
                List.of(),
                type,
                new NamedAttribute(
                        "value",
                        DenseElementsAttr.splatBits(type, bits(type.elementType(), value))));
    }

    /** A rank-0 constant. */
    public Value scalar(ElementType elementType, double value) {
        return constant(TensorType.of(elementType), value);
    }

    /** A splat constant shaped and typed like {@code like}. */
    public Value splatLike(Value like, double value) {
        return constant(type(like), value);
    }

    /** A dense f32 constant. */
    public Value constantF32(float[] values, long... dims) {
        TensorType t = TensorType.of(FloatType.F32, dims);
        requireCount(values.length, t);
        ByteBuffer bb = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) {
            bb.putFloat(v);
        }
        return emit1(
                "stablehlo.constant",
                List.of(),
                t,
                new NamedAttribute("value", new DenseElementsAttr(t, bb.array(), false)));
    }

    /** A dense i32 constant. */
    public Value constantI32(int[] values, long... dims) {
        TensorType t = TensorType.of(IntegerType.I32, dims);
        requireCount(values.length, t);
        ByteBuffer bb = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int v : values) {
            bb.putInt(v);
        }
        return emit1(
                "stablehlo.constant",
                List.of(),
                t,
                new NamedAttribute("value", new DenseElementsAttr(t, bb.array(), false)));
    }

    /**
     * A dense 64-bit integer constant of {@code type} ({@code i64} or {@code ui64}): each long's
     * bits as given, so values at or above 2^63 fit a {@code ui64} (a {@code double} cannot hold
     * them, see {@link #constant}).
     */
    public Value constantI64(IntegerType type, long[] values, long... dims) {
        if (type.bitWidth() != 64) {
            throw new IllegalArgumentException("constantI64 of " + type);
        }
        TensorType t = TensorType.of(type, dims);
        requireCount(values.length, t);
        ByteBuffer bb = ByteBuffer.allocate(values.length * 8).order(ByteOrder.LITTLE_ENDIAN);
        for (long v : values) {
            bb.putLong(v);
        }
        return emit1(
                "stablehlo.constant",
                List.of(),
                t,
                new NamedAttribute("value", new DenseElementsAttr(t, bb.array(), false)));
    }

    private static void requireCount(int count, TensorType t) {
        if (count != t.numElements()) {
            throw new IllegalArgumentException(count + " values for " + t.mlir());
        }
    }

    /** Raw storage bits of {@code value} in {@code et}. */
    static long bits(ElementType et, double value) {
        if (et instanceof FloatType ft) {
            return ft.format().encode(value);
        }
        if (et instanceof IntegerType it) {
            if (it.isBoolean()) {
                return value != 0 ? 1 : 0;
            }
            long v = (long) value;
            return it.bitWidth() == 64 ? v : v & ((1L << it.bitWidth()) - 1);
        }
        throw new IllegalArgumentException("no constant of " + et);
    }

    // ============================================================ element-wise

    private Value binary(String name, Value a, Value b) {
        if (!type(a).equals(type(b))) {
            throw new IllegalArgumentException(
                    name + ": operand types differ: " + type(a).mlir() + " vs " + type(b).mlir());
        }
        return emit1("stablehlo." + name, List.of(a, b), type(a));
    }

    private Value unary(String name, Value a) {
        return emit1("stablehlo." + name, List.of(a), type(a));
    }

    public Value add(Value a, Value b) {
        return binary("add", a, b);
    }

    public Value sub(Value a, Value b) {
        return binary("subtract", a, b);
    }

    public Value mul(Value a, Value b) {
        return binary("multiply", a, b);
    }

    public Value div(Value a, Value b) {
        return binary("divide", a, b);
    }

    public Value max(Value a, Value b) {
        return binary("maximum", a, b);
    }

    public Value min(Value a, Value b) {
        return binary("minimum", a, b);
    }

    public Value pow(Value a, Value b) {
        return binary("power", a, b);
    }

    public Value and(Value a, Value b) {
        return binary("and", a, b);
    }

    public Value or(Value a, Value b) {
        return binary("or", a, b);
    }

    public Value xor(Value a, Value b) {
        return binary("xor", a, b);
    }

    /**
     * {@code stablehlo.remainder}: the sign of the dividend (C's {@code %}); on {@code uiN},
     * unsigned ({@code Long.remainderUnsigned}).
     */
    public Value remainder(Value a, Value b) {
        return binary("remainder", a, b);
    }

    public Value shiftLeft(Value a, Value b) {
        return binary("shift_left", a, b);
    }

    public Value shiftRightLogical(Value a, Value b) {
        return binary("shift_right_logical", a, b);
    }

    public Value neg(Value a) {
        return unary("negate", a);
    }

    public Value abs(Value a) {
        return unary("abs", a);
    }

    /** {@code -1, 0, +1} by sign ({@code Math.signum}: ±0 and NaN stay themselves). */
    public Value sign(Value a) {
        return unary("sign", a);
    }

    public Value exp(Value a) {
        return unary("exponential", a);
    }

    public Value log(Value a) {
        return unary("log", a);
    }

    public Value log1p(Value a) {
        return unary("log_plus_one", a);
    }

    public Value sqrt(Value a) {
        return unary("sqrt", a);
    }

    public Value rsqrt(Value a) {
        return unary("rsqrt", a);
    }

    public Value tanh(Value a) {
        return unary("tanh", a);
    }

    public Value logistic(Value a) {
        return unary("logistic", a);
    }

    public Value cos(Value a) {
        return unary("cosine", a);
    }

    public Value sin(Value a) {
        return unary("sine", a);
    }

    /** {@code a + c} for a scalar {@code c}. */
    public Value addScalar(Value a, double c) {
        return add(a, splatLike(a, c));
    }

    /** {@code a * c} for a scalar {@code c}. */
    public Value mulScalar(Value a, double c) {
        return mul(a, splatLike(a, c));
    }

    /** {@code x * logistic(x)}. */
    public Value silu(Value x) {
        return mul(x, logistic(x));
    }

    /** {@code stablehlo.compare}; the result is {@code i1}. */
    public Value compare(Cmp direction, Value a, Value b) {
        if (!type(a).equals(type(b))) {
            throw new IllegalArgumentException(
                    "compare: operand types differ: " + type(a).mlir() + " vs " + type(b).mlir());
        }
        ElementType et = type(a).elementType();
        String compareType =
                et instanceof FloatType
                        ? "FLOAT"
                        : et instanceof IntegerType it && (it.isBoolean() || it.isUnsigned())
                                ? "UNSIGNED"
                                : "SIGNED";
        return emit1(
                "stablehlo.compare",
                List.of(a, b),
                type(a).withElementType(IntegerType.I1),
                new NamedAttribute(
                        "comparison_direction",
                        EnumAttr.stablehlo("comparison_direction", direction.name())),
                new NamedAttribute(
                        "compare_type", EnumAttr.stablehlo("comparison_type", compareType)));
    }

    /** {@code pred ? t : f} element-wise ({@code pred} is {@code i1}, same shape, or rank 0). */
    public Value select(Value pred, Value t, Value f) {
        if (!type(t).equals(type(f))) {
            throw new IllegalArgumentException(
                    "select: branch types differ: " + type(t).mlir() + " vs " + type(f).mlir());
        }
        return emit1("stablehlo.select", List.of(pred, t, f), type(t));
    }

    /** {@code stablehlo.convert}, a no-op when the element type already matches. */
    public Value convert(Value v, ElementType to) {
        if (type(v).elementType().equals(to)) {
            return v;
        }
        return emit1("stablehlo.convert", List.of(v), type(v).withElementType(to));
    }

    /** {@code stablehlo.bitcast_convert} between element types of the same bit width. */
    public Value bitcastConvert(Value v, ElementType to) {
        return emit1("stablehlo.bitcast_convert", List.of(v), type(v).withElementType(to));
    }

    // ============================================================ shapes

    /** {@code stablehlo.reshape}, a no-op on the same dims. */
    public Value reshape(Value v, long... dims) {
        TensorType t = type(v);
        if (Arrays.equals(t.dims(), dims)) {
            return v;
        }
        TensorType to = t.withShape(dims);
        if (to.numElements() != t.numElements()) {
            throw new IllegalArgumentException(
                    "reshape " + t.mlir() + " to " + Arrays.toString(dims));
        }
        return emit1("stablehlo.reshape", List.of(v), to);
    }

    /** {@code stablehlo.broadcast_in_dim}: operand axis i becomes result axis {@code map[i]}. */
    public Value broadcastInDim(Value v, long[] map, long... shape) {
        TensorType t = type(v);
        if (map.length != t.rank()) {
            throw new IllegalArgumentException(
                    "broadcast_in_dim: " + map.length + " axes for " + t.mlir());
        }
        for (int i = 0; i < map.length; i++) {
            long d = t.dim(i);
            if (d != 1 && d != shape[(int) map[i]]) {
                throw new IllegalArgumentException(
                        "broadcast_in_dim " + t.mlir() + " to " + Arrays.toString(shape));
            }
        }
        if (Arrays.equals(t.dims(), shape)) {
            return v;
        }
        return emit1(
                "stablehlo.broadcast_in_dim",
                List.of(v),
                t.withShape(shape),
                new NamedAttribute("broadcast_dimensions", DenseArrayAttr.i64(map)));
    }

    /** numpy-style broadcast: operand axes align with the trailing result axes. */
    public Value broadcastTo(Value v, long... shape) {
        int rank = type(v).rank();
        long[] map = new long[rank];
        for (int i = 0; i < rank; i++) {
            map[i] = shape.length - rank + i;
        }
        return broadcastInDim(v, map, shape);
    }

    /** {@code stablehlo.transpose}: result axis i is operand axis {@code perm[i]}. */
    public Value transpose(Value v, long... perm) {
        TensorType t = type(v);
        long[] out = new long[perm.length];
        boolean identity = true;
        for (int i = 0; i < perm.length; i++) {
            out[i] = t.dim((int) perm[i]);
            identity &= perm[i] == i;
        }
        if (identity) {
            return v;
        }
        return emit1(
                "stablehlo.transpose",
                List.of(v),
                t.withShape(out),
                new NamedAttribute("permutation", DenseArrayAttr.i64(perm)));
    }

    /** {@code stablehlo.slice} with unit strides. */
    public Value slice(Value v, long[] start, long[] limit) {
        long[] strides = new long[start.length];
        Arrays.fill(strides, 1);
        return slice(v, start, limit, strides);
    }

    /** {@code stablehlo.slice}. */
    public Value slice(Value v, long[] start, long[] limit, long[] strides) {
        TensorType t = type(v);
        long[] out = new long[t.rank()];
        for (int i = 0; i < out.length; i++) {
            if (start[i] < 0 || limit[i] > t.dim(i) || start[i] > limit[i]) {
                throw new IllegalArgumentException(
                        "slice ["
                                + Arrays.toString(start)
                                + ", "
                                + Arrays.toString(limit)
                                + ") of "
                                + t.mlir());
            }
            out[i] = (limit[i] - start[i] + strides[i] - 1) / strides[i];
        }
        return emit1(
                "stablehlo.slice",
                List.of(v),
                t.withShape(out),
                new NamedAttribute("start_indices", DenseArrayAttr.i64(start)),
                new NamedAttribute("limit_indices", DenseArrayAttr.i64(limit)),
                new NamedAttribute("strides", DenseArrayAttr.i64(strides)));
    }

    /** {@code [from, to)} along {@code axis}, everything along the other axes. */
    public Value sliceAxis(Value v, int axis, long from, long to) {
        long[] d = dims(v);
        long[] start = new long[d.length];
        long[] limit = d.clone();
        start[axis] = from;
        limit[axis] = to;
        return slice(v, start, limit);
    }

    /** {@code stablehlo.dynamic_slice}: one rank-0 integer start per axis. */
    public Value dynamicSlice(Value v, List<Value> starts, long... sizes) {
        TensorType t = type(v);
        if (starts.size() != t.rank() || sizes.length != t.rank()) {
            throw new IllegalArgumentException("dynamic_slice: rank mismatch for " + t.mlir());
        }
        List<Value> operands = new ArrayList<>();
        operands.add(v);
        operands.addAll(starts);
        return emit1(
                "stablehlo.dynamic_slice",
                operands,
                t.withShape(sizes),
                new NamedAttribute("slice_sizes", DenseArrayAttr.i64(sizes)));
    }

    /**
     * {@code stablehlo.dynamic_update_slice}: {@code update} written into {@code operand} at {@code
     * starts}. Note: StableHLO clamps starts so the update fits, it never writes out of bounds.
     */
    public Value dynamicUpdateSlice(Value operand, Value update, List<Value> starts) {
        TensorType t = type(operand);
        if (starts.size() != t.rank() || type(update).rank() != t.rank()) {
            throw new IllegalArgumentException(
                    "dynamic_update_slice: rank mismatch for " + t.mlir());
        }
        if (!type(update).elementType().equals(t.elementType())) {
            throw new IllegalArgumentException(
                    "dynamic_update_slice: " + type(update).mlir() + " into " + t.mlir());
        }
        List<Value> operands = new ArrayList<>();
        operands.add(operand);
        operands.add(update);
        operands.addAll(starts);
        return emit1("stablehlo.dynamic_update_slice", operands, t);
    }

    /** {@code stablehlo.concatenate} along {@code axis}. */
    public Value concatenate(int axis, Value... values) {
        if (values.length == 1) {
            return values[0];
        }
        TensorType first = type(values[0]);
        long[] out = first.dims();
        out[axis] = 0;
        for (Value v : values) {
            out[axis] += type(v).dim(axis);
        }
        return emit1(
                "stablehlo.concatenate",
                List.of(values),
                first.withShape(out),
                new NamedAttribute("dimension", IntegerAttr.i64(axis)));
    }

    /** {@code stablehlo.iota} along {@code axis} of a tensor of {@code shape}. */
    public Value iota(ElementType elementType, int axis, long... shape) {
        return emit1(
                "stablehlo.iota",
                List.of(),
                TensorType.of(elementType, shape),
                new NamedAttribute("iota_dimension", IntegerAttr.i64(axis)));
    }

    // ============================================================ contractions, reductions

    /**
     * {@code stablehlo.dot_general}. Result axes: batch axes, then lhs free axes, then rhs free
     * axes. The result element type is the lhs one (operands must agree).
     */
    public Value dotGeneral(
            Value lhs,
            Value rhs,
            long[] lhsBatch,
            long[] rhsBatch,
            long[] lhsContract,
            long[] rhsContract) {
        TensorType l = type(lhs);
        TensorType r = type(rhs);
        if (!l.elementType().equals(r.elementType())) {
            throw new IllegalArgumentException("dot_general: " + l.mlir() + " · " + r.mlir());
        }
        for (int i = 0; i < lhsBatch.length; i++) {
            check(l.dim((int) lhsBatch[i]) == r.dim((int) rhsBatch[i]), "batch", l, r);
        }
        for (int i = 0; i < lhsContract.length; i++) {
            check(l.dim((int) lhsContract[i]) == r.dim((int) rhsContract[i]), "contract", l, r);
        }
        List<Long> out = new ArrayList<>();
        for (long b : lhsBatch) {
            out.add(l.dim((int) b));
        }
        addFree(out, l, lhsBatch, lhsContract);
        addFree(out, r, rhsBatch, rhsContract);
        TensorType result =
                TensorType.of(l.elementType(), out.stream().mapToLong(Long::longValue).toArray());
        return emit1(
                "stablehlo.dot_general",
                List.of(lhs, rhs),
                result,
                new NamedAttribute(
                        "dot_dimension_numbers",
                        new DotDimensionNumbers(lhsBatch, rhsBatch, lhsContract, rhsContract)
                                .toAttribute()));
    }

    private static void check(boolean ok, String what, TensorType l, TensorType r) {
        if (!ok) {
            throw new IllegalArgumentException(
                    "dot_general " + what + " dims differ: " + l.mlir() + " · " + r.mlir());
        }
    }

    private static void addFree(List<Long> out, TensorType t, long[] batch, long[] contract) {
        for (int i = 0; i < t.rank(); i++) {
            if (!contains(batch, i) && !contains(contract, i)) {
                out.add(t.dim(i));
            }
        }
    }

    private static boolean contains(long[] a, long v) {
        for (long x : a) {
            if (x == v) {
                return true;
            }
        }
        return false;
    }

    /**
     * {@code stablehlo.reduce} of one operand over {@code axes} with the combiner {@code
     * stablehlo.<combiner>} ({@code add}, {@code maximum}, {@code minimum}, {@code multiply}...).
     */
    public Value reduce(Value x, double init, String combiner, long... axes) {
        TensorType t = type(x);
        TensorType scalarType = TensorType.of(t.elementType());
        Value initValue = constant(scalarType, init);
        List<Long> kept = new ArrayList<>();
        for (int i = 0; i < t.rank(); i++) {
            if (!contains(axes, i)) {
                kept.add(t.dim(i));
            }
        }
        Block body = new Block();
        Value l = body.addArgument(scalarType, null);
        Value r = body.addArgument(scalarType, null);
        HloBuilder bb = new HloBuilder(body);
        Value c = bb.emit1("stablehlo." + combiner, List.of(l, r), scalarType);
        bb.emit("stablehlo.return", List.of(c), List.of(), List.of(), List.of());
        return emit(
                        "stablehlo.reduce",
                        List.of(x, initValue),
                        List.of(t.withShape(kept.stream().mapToLong(Long::longValue).toArray())),
                        List.of(new NamedAttribute("dimensions", DenseArrayAttr.i64(axes))),
                        List.of(Region.of(body)))
                .result(0);
    }

    public Value reduceSum(Value x, long... axes) {
        return reduce(x, 0.0, "add", axes);
    }

    public Value reduceMax(Value x, long... axes) {
        return reduce(x, Double.NEGATIVE_INFINITY, "maximum", axes);
    }

    // ============================================================ indexing

    /**
     * Rows of {@code table} ({@code [n, d...]}) at {@code indices} ({@code [k]}, integer) → {@code
     * [k, d...]}: numpy {@code take(table, indices, axis=0)}.
     */
    public Value take(Value table, Value indices) {
        TensorType t = type(table);
        TensorType it = type(indices);
        if (it.rank() != 1) {
            throw new IllegalArgumentException("take: indices must be rank 1: " + it.mlir());
        }
        int rank = t.rank();
        long[] offsetDims = new long[rank - 1];
        long[] sliceSizes = t.dims();
        sliceSizes[0] = 1;
        long[] out = new long[rank];
        out[0] = it.dim(0);
        for (int i = 1; i < rank; i++) {
            offsetDims[i - 1] = i;
            out[i] = t.dim(i);
        }
        GatherDimensionNumbers dn =
                new GatherDimensionNumbers(
                        offsetDims, new long[] {0}, new long[0], new long[0], new long[] {0}, 1);
        return emit1(
                "stablehlo.gather",
                List.of(table, indices),
                t.withShape(out),
                new NamedAttribute("dimension_numbers", dn.toAttribute()),
                new NamedAttribute("slice_sizes", DenseArrayAttr.i64(sliceSizes)));
    }

    /**
     * The {@code k} largest along the last axis, largest first, ties in index order (the semantics
     * of {@code chlo.top_k} and of jinfer's {@code Moe.selectTopK}). Emitted as a stable {@code
     * stablehlo.sort} of (values, iota) plus a {@code slice}, because CHLO has no VHLO form and
     * cannot go into a portable artifact; {@link #topKChlo} emits the CHLO op.
     */
    public TopK topK(Value x, long k) {
        TensorType t = type(x);
        int last = t.rank() - 1;
        Value iota = iota(IntegerType.I32, last, t.dims());
        Block cmp = new Block();
        TensorType sv = TensorType.of(t.elementType());
        TensorType si = TensorType.of(IntegerType.I32);
        Value a = cmp.addArgument(sv, null);
        Value bv = cmp.addArgument(sv, null);
        cmp.addArgument(si, null);
        cmp.addArgument(si, null);
        HloBuilder cb = new HloBuilder(cmp);
        Value gt = cb.compare(Cmp.GT, a, bv);
        cb.emit("stablehlo.return", List.of(gt), List.of(), List.of(), List.of());
        Operation sort =
                emit(
                        "stablehlo.sort",
                        List.of(x, iota),
                        List.of(t, iota.type()),
                        List.of(
                                new NamedAttribute("dimension", IntegerAttr.i64(last)),
                                new NamedAttribute("is_stable", BoolAttr.TRUE)),
                        List.of(Region.of(cmp)));
        return new TopK(
                sliceAxis(sort.result(0), last, 0, k), sliceAxis(sort.result(1), last, 0, k));
    }

    /**
     * A stable {@code stablehlo.sort} of rank-1 {@code keys}, ascending, carrying {@code values}
     * (same length) along: the sorted keys first, then the values in the keys' new order.
     */
    public List<Value> sortAscending(Value keys, Value... values) {
        TensorType kt = type(keys);
        if (kt.rank() != 1) {
            throw new IllegalArgumentException("sortAscending: keys must be rank 1: " + kt.mlir());
        }
        List<Value> operands = new ArrayList<>();
        operands.add(keys);
        operands.addAll(List.of(values));
        Block cmp = new Block();
        Value a = null, bv = null;
        for (Value v : operands) {
            TensorType s = TensorType.of(type(v).elementType());
            Value l = cmp.addArgument(s, null);
            Value r = cmp.addArgument(s, null);
            if (a == null) {
                a = l;
                bv = r;
            }
        }
        HloBuilder cb = new HloBuilder(cmp);
        Value lt = cb.compare(Cmp.LT, a, bv);
        cb.emit("stablehlo.return", List.of(lt), List.of(), List.of(), List.of());
        return emit(
                        "stablehlo.sort",
                        operands,
                        operands.stream().map(Value::type).toList(),
                        List.of(
                                new NamedAttribute("dimension", IntegerAttr.i64(0)),
                                new NamedAttribute("is_stable", BoolAttr.TRUE)),
                        List.of(Region.of(cmp)))
                .results();
    }

    /** {@code chlo.top_k} (text and XLA only: no portable artifact, see {@link #topK}). */
    public TopK topKChlo(Value x, long k) {
        TensorType t = type(x);
        long[] d = t.dims();
        d[d.length - 1] = k;
        Operation op =
                emit(
                        "chlo.top_k",
                        List.of(x),
                        List.of(t.withShape(d), TensorType.of(IntegerType.I32, d)),
                        List.of(new NamedAttribute("k", IntegerAttr.i64(k))),
                        List.of());
        return new TopK(op.result(0), op.result(1));
    }

    // ============================================================ control flow

    /**
     * {@code stablehlo.while}: {@code cond} gets the loop values and returns an {@code i1} scalar,
     * {@code body} gets them and returns their next values (same types).
     *
     * <p>The regions may only use their own arguments and values: anything else from outside must
     * be carried as a loop value (MLIR allows captures, but jota's interpreter and some consumers
     * do not). A capture fails here.
     */
    public List<Value> whileLoop(
            List<Value> init, Function<Ctx, Value> cond, Function<Ctx, List<Value>> body) {
        List<Type> types = init.stream().map(Value::type).toList();
        Region condRegion = region(types, ctx -> List.of(cond.apply(ctx)));
        Region bodyRegion = region(types, body);
        return emit("stablehlo.while", init, types, List.of(), List.of(condRegion, bodyRegion))
                .results();
    }

    /** A region body under construction: its builder and its block arguments. */
    public record Ctx(HloBuilder b, List<Value> args) {
        public Value arg(int i) {
            return args.get(i);
        }
    }

    private static Region region(List<Type> argTypes, Function<Ctx, List<Value>> fill) {
        Block blk = new Block();
        for (Type t : argTypes) {
            blk.addArgument(t, null);
        }
        HloBuilder bb = new HloBuilder(blk);
        List<Value> results = fill.apply(new Ctx(bb, blk.arguments()));
        bb.emit("stablehlo.return", results, List.of(), List.of(), List.of());
        requireNoCapture(blk, new java.util.HashSet<>());
        return Region.of(blk);
    }

    /** Fails when an operation of {@code blk} (or nested) uses a value defined outside. */
    private static void requireNoCapture(Block blk, java.util.Set<Value> defined) {
        defined.addAll(blk.arguments());
        for (Operation op : blk.operations()) {
            for (Value v : op.operands()) {
                if (!defined.contains(v)) {
                    throw new IllegalArgumentException(
                            op.name()
                                    + " in a while region uses a value defined outside the region;"
                                    + " carry it as a loop value");
                }
            }
            for (Region r : op.regions()) {
                for (Block inner : r.blocks()) {
                    requireNoCapture(inner, new java.util.HashSet<>(defined));
                }
            }
            defined.addAll(op.results());
        }
    }

    /** {@code func.call @callee(args)}. */
    public List<Value> call(HloFunction callee, List<Value> args) {
        return emit(
                        "func.call",
                        args,
                        callee.type().results(),
                        List.of(new NamedAttribute("callee", SymbolRefAttr.of(callee.name()))),
                        List.of())
                .results();
    }
}
