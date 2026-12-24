package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.DataType;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

/**
 * Weight storage formats (plan §4): float tensors, or GGUF blocks passed as their raw bytes and
 * dequantized in the program ({@code RAW} mode).
 *
 * <p>A block-quantized tensor of logical dims {@code [L..., K]} is stored as {@code tensor<L... x
 * K/epb x blockBytes x i8>}: the GGUF bytes unchanged, signless {@code i8} because runtimes have no
 * common unsigned byte type (IREE's ABI has none); the decoders mask to {@code 0..255}. {@link
 * #dequant} emits the GGUF formulas with integer {@code and / or / shift} and f32 {@code multiply /
 * subtract} in the order of jinfer's scalar decoders (jam {@code Decode}), so the interpreter
 * reproduces {@code Convert.copyToF32} bit for bit.
 */
public final class Quant {

    private Quant() {}

    /** A storage format: elements and bytes per block (1 and the element size for floats). */
    public enum Format {
        F32(1, 4),
        F16(1, 2),
        BF16(1, 2),
        Q8_0(32, 34),
        Q4_0(32, 18),
        Q4_1(32, 20),
        Q5_0(32, 22),
        Q5_1(32, 24),
        MXFP4(32, 17),
        NVFP4(64, 36),
        Q1_0(128, 18),
        Q2_0(64, 18),
        PQ2_0(128, 34),
        PTQ1_0(128, 28),
        TQ1_0(256, 54),
        TQ2_0(256, 66),
        Q4_K(256, 144),
        Q5_K(256, 176),
        Q6_K(256, 210);

        private final int elementsPerBlock;
        private final int blockBytes;

        Format(int elementsPerBlock, int blockBytes) {
            this.elementsPerBlock = elementsPerBlock;
            this.blockBytes = blockBytes;
        }

        public int elementsPerBlock() {
            return elementsPerBlock;
        }

        public int blockBytes() {
            return blockBytes;
        }

        public boolean isBlock() {
            return elementsPerBlock > 1;
        }

        /** The format matching a jinfer / GGUF data type, if this class decodes it. */
        public static Optional<Format> of(DataType t) {
            for (Format f : values()) {
                if (f.dataType().equals(t)) {
                    return Optional.of(f);
                }
            }
            return Optional.empty();
        }

        /** The jota / GGUF data type of this format. */
        public DataType dataType() {
            return switch (this) {
                case F32 -> DataType.FP32;
                case F16 -> DataType.FP16;
                case BF16 -> DataType.BF16;
                case Q8_0 -> DataType.Q8_0;
                case Q4_0 -> DataType.Q4_0;
                case Q4_1 -> DataType.Q4_1;
                case Q5_0 -> DataType.Q5_0;
                case Q5_1 -> DataType.Q5_1;
                case MXFP4 -> DataType.MXFP4;
                case NVFP4 -> DataType.NVFP4;
                case Q1_0 -> DataType.Q1_0;
                case Q2_0 -> DataType.Q2_0;
                case PQ2_0 -> DataType.PQ2_0;
                case PTQ1_0 -> DataType.PTQ1_0;
                case TQ1_0 -> DataType.TQ1_0;
                case TQ2_0 -> DataType.TQ2_0;
                case Q4_K -> DataType.Q4_K;
                case Q5_K -> DataType.Q5_K;
                case Q6_K -> DataType.Q6_K;
            };
        }

        /** The float format of an element type (f32 / f16 / bf16). */
        public static Format of(ElementType t) {
            if (t.equals(FloatType.F32)) {
                return F32;
            }
            if (t.equals(FloatType.F16)) {
                return F16;
            }
            if (t.equals(FloatType.BF16)) {
                return BF16;
            }
            throw new IllegalArgumentException("no weight format for " + t.mlir());
        }
    }

    /** The argument type holding a tensor of logical {@code dims} in format {@code f}. */
    public static TensorType storage(Format f, long... dims) {
        return switch (f) {
            case F32 -> TensorType.of(FloatType.F32, dims);
            case F16 -> TensorType.of(FloatType.F16, dims);
            case BF16 -> TensorType.of(FloatType.BF16, dims);
            default -> {
                long k = dims[dims.length - 1];
                if (dims.length == 0 || k % f.elementsPerBlock() != 0) {
                    throw new IllegalArgumentException(
                            f
                                    + " needs a last dim multiple of "
                                    + f.elementsPerBlock()
                                    + ": "
                                    + Arrays.toString(dims));
                }
                long[] s = Arrays.copyOf(dims, dims.length + 1);
                s[dims.length - 1] = k / f.elementsPerBlock();
                s[dims.length] = f.blockBytes();
                yield TensorType.of(IntegerType.I8, s);
            }
        };
    }

    /** The logical dims of a value stored in format {@code f}. */
    public static long[] logicalDims(Format f, Value stored) {
        long[] d = HloBuilder.dims(stored);
        if (!f.isBlock()) {
            return d;
        }
        long[] out = Arrays.copyOf(d, d.length - 1);
        out[out.length - 1] = d[d.length - 2] * f.elementsPerBlock();
        return out;
    }

    /** {@code stored} (see {@link #storage}) as f32 of its logical dims. */
    public static Value dequant(HloBuilder b, Format f, Value stored) {
        return dequant(b, f, stored, null);
    }

    /**
     * {@link #dequant}, made data-dependent on {@code gate} (an {@code i1} scalar that is false at
     * run time; null: none) so the decode cannot be scheduled before {@code gate} is computed. A
     * plain value is selected against it ({@code gate ? 0 : stored}, fused into the convert); a
     * block format selects only its per-block scales, the small tensors behind {@link #perBlock}'s
     * barrier, so the stored bytes are never copied.
     */
    public static Value dequant(HloBuilder b, Format f, Value stored, Value gate) {
        if (!f.isBlock()) {
            return b.convert(gated(b, gate, stored), FloatType.F32);
        }
        return b.reshape(dequantBlocks(b, f, stored, gate), logicalDims(f, stored));
    }

    /**
     * The shape of one decoded block, row-major in element order: {@code Q8_0 [32]}, {@code Q4_0 /
     * Q4_1 / Q5_0 / Q5_1 / MXFP4 [2 halves, 16]} (element {@code 16h + j}: low or high nibble of
     * byte {@code j}), {@code NVFP4 [4 sub-blocks, 2 halves, 8]}, {@code Q4_K / Q5_K [4 groups, 2
     * halves, 32]}, {@code Q6_K [2 halves, 2, 2, 2, 16]} (element {@code 128h + 64a + 32b + 16c +
     * e}), {@code Q1_0 [16 bytes, 8 bits]}, {@code Q2_0 / PQ2_0 [qk/4 bytes, 4 codes]}, {@code
     * TQ2_0 [2 halves, 4 codes, 32]}, {@code PTQ1_0 [128]} and {@code TQ1_0 [256]} (their base-3
     * stages are concatenated); the scale of an element is constant along the last axis.
     */
    public static long[] blockShape(Format f) {
        return switch (f) {
            case Q8_0 -> new long[] {32};
            case Q4_0, Q4_1, Q5_0, Q5_1, MXFP4 -> new long[] {2, 16};
            case NVFP4 -> new long[] {4, 2, 8};
            case Q1_0 -> new long[] {16, 8};
            case Q2_0 -> new long[] {16, 4};
            case PQ2_0 -> new long[] {32, 4};
            case TQ2_0 -> new long[] {2, 4, 32};
            case PTQ1_0 -> new long[] {128};
            case TQ1_0 -> new long[] {256};
            case Q4_K, Q5_K -> new long[] {4, 2, 32};
            case Q6_K -> new long[] {2, 2, 2, 2, 16};
            default -> new long[] {1};
        };
    }

    /**
     * {@code stored} ({@code [L..., nb, blockBytes]}) decoded as {@code [L..., nb, blockShape...]}
     * f32: reshaping it gives {@link #dequant}; contracting it directly (see {@code Linear}) keeps
     * reshapes out of the element-wise decode, which backends fuse into one loop.
     */
    public static Value dequantBlocks(HloBuilder b, Format f, Value stored) {
        return dequantBlocks(b, f, stored, null);
    }

    /**
     * {@link #dequantBlocks}, its per-block scales gated as in {@link #dequant(HloBuilder, Format,
     * Value, Value)}.
     */
    public static Value dequantBlocks(HloBuilder b, Format f, Value stored, Value gate) {
        long[] lead = Arrays.copyOf(HloBuilder.dims(stored), HloBuilder.dims(stored).length - 1);
        return switch (f) {
            case Q8_0 -> q8_0(b, stored, lead, gate);
            case Q4_0 -> q4_0(b, stored, lead, gate);
            case Q4_1 -> q4_1(b, stored, lead, gate);
            case Q5_0 -> q5_0(b, stored, lead, gate);
            case Q5_1 -> q5_1(b, stored, lead, gate);
            case MXFP4 -> mxfp4(b, stored, lead, gate);
            case NVFP4 -> nvfp4(b, stored, lead, gate);
            case Q1_0 -> q1_0(b, stored, lead, gate);
            case Q2_0 -> q2(b, stored, lead, 64, gate);
            case PQ2_0 -> q2(b, stored, lead, 128, gate);
            case PTQ1_0 ->
                    ternary(
                            b,
                            stored,
                            lead,
                            26,
                            new int[][] {{0, 16, 5}, {16, 8, 5}, {24, 2, 4}},
                            gate);
            case TQ1_0 ->
                    ternary(
                            b,
                            stored,
                            lead,
                            52,
                            new int[][] {{0, 32, 5}, {32, 16, 5}, {48, 4, 4}},
                            gate);
            case TQ2_0 -> tq2_0(b, stored, lead, gate);
            case Q4_K -> q4_k(b, stored, lead, gate);
            case Q5_K -> q5_k(b, stored, lead, gate);
            case Q6_K -> q6_k(b, stored, lead, gate);
            default -> throw new IllegalArgumentException(f + " is not a block format");
        };
    }

    /** The formats {@link #planes} decodes. */
    public static boolean hasPlanes(Format f) {
        return f == Format.Q4_K || f == Format.Q5_K || f == Format.Q6_K;
    }

    /**
     * {@code stored} ({@code [L..., out, nb, blockBytes]}, {@code L} any leading batch dims) as
     * planes for a contraction that fuses the decode (IREE, {@code Linear.applyPlanes}, {@code
     * Linear.batchedPlanes}): {@code n} planes {@code [L..., out, P, w]} f32, the planes taking
     * turns every 32 elements and each such run being {@code 32 / w} groups. {@code w} is the span
     * of one scale, so that every scale has the shape {@code [L..., out, P]}. Q4_K, Q5_K: {@code n
     * = 2, w = 32}, element {@code [.., r, 4b + g, e]} of plane {@code h} is element {@code 32·(2g
     * + h) + e} of block {@code b} (the low, {@code h = 0}, or high nibble of byte {@code 32g +
     * e}). Q6_K: {@code n = 4, w = 16} (see {@link #q6kPlanes}). Each plane is decoded from the i8
     * bytes by i8 operations only ({@code q & 15}, {@code q >>> 4}), its scales of a lower rank:
     * IREE clones such a "bit-extend" decode into the contraction's dispatch, so the f32 weight is
     * never written; an i32 operand of full rank (the {@code iota} shift of {@link #nibble}) or a
     * reshape between decode and dot stops it, also the reshape left by a scale broadcast over a
     * part of the last axis.
     *
     * <p>The scales are behind the per-block barrier even when {@link #SCALE_BARRIERS} is false:
     * without it IREE merges the scale computation into the Q6_K decode, whose split axes leave
     * such a reshape. The Q5_K decode is not fused by IREE 3.14.0 even with it: the per-group shift
     * of the fifth bit splits the axes too.
     */
    public static Value[] planes(HloBuilder b, Format f, Value stored) {
        if (!hasPlanes(f)) {
            throw new IllegalArgumentException(f + " has no plane decode");
        }
        long[] lead = Arrays.copyOf(HloBuilder.dims(stored), HloBuilder.dims(stored).length - 1);
        if (lead.length < 2) {
            throw new IllegalArgumentException("planes of [..., out, nb, bytes] only");
        }
        return ScopedValue.where(SCALE_BARRIERS, true).call(() -> planes(b, f, stored, lead));
    }

    private static Value[] planes(HloBuilder b, Format f, Value stored, long[] lead) {
        if (f == Format.Q6_K) {
            return q6kPlanes(b, stored, lead);
        }
        if (f == Format.Q5_K) {
            return q5kPlanes(b, stored, lead);
        }
        long[] outDims = Arrays.copyOf(lead, lead.length - 1);
        long groups = lead[lead.length - 1] * 4;
        long[] ps = dims(outDims, groups, 32);
        long[] small = dims(outDims, groups);
        Value[] dm = scalesAndMins(b, stored, lead, null); // [lead..., 4, 2] each
        int hAxis = lead.length + 1;
        Value q = b.reshape(bytes(b, stored, 16, 144), ps); // i8
        Value[] planes = new Value[2];
        for (int h = 0; h < 2; h++) {
            Value nib =
                    h == 0
                            ? b.and(q, b.splatLike(q, 15))
                            : b.shiftRightLogical(q, b.splatLike(q, 4));
            Value sc = b.reshape(b.sliceAxis(dm[0], hAxis, h, h + 1), small);
            Value mn = b.reshape(b.sliceAxis(dm[1], hAxis, h, h + 1), small);
            planes[h] =
                    b.sub(
                            b.mul(b.convert(nib, FloatType.F32), expand(b, sc, ps)),
                            expand(b, mn, ps));
        }
        return planes;
    }

    /**
     * Q5_K planes: the Q4_K planes with the fifth bit added. Element {@code (g, h, e)} of block
     * {@code b} is plane {@code h}, group {@code g} ({@code P = 4b + g}), lane {@code e}: its
     * nibble (low for {@code h = 0}, high for {@code h = 1}) plus {@code 16} times bit {@code 2g +
     * h} of {@code qh[e]}. The bit is a shift by a per-group constant ({@code [4, 1]}, broadcast
     * over the block and lanes: no iota, no concatenate), of the i8 {@code qh} broadcast over the
     * four groups: the decode stays a bit-extend.
     */
    private static Value[] q5kPlanes(HloBuilder b, Value stored, long[] lead) {
        long[] outDims = Arrays.copyOf(lead, lead.length - 1);
        long[] ps = dims(outDims, lead[lead.length - 1] * 4, 32);
        long[] small = dims(outDims, lead[lead.length - 1] * 4);
        Value[] dm = scalesAndMins(b, stored, lead, null); // [lead..., 4, 2] each
        int hAxis = lead.length + 1;
        Value q = b.reshape(bytes(b, stored, 48, 176), ps); // i8, the nibbles
        // qh[32] of each block, broadcast over its four groups: [lead..., 4, 32] → ps
        long[] map = new long[lead.length + 1];
        for (int i = 0; i < lead.length; i++) {
            map[i] = i;
        }
        map[lead.length] = lead.length + 1;
        Value qh =
                b.reshape(b.broadcastInDim(bytes(b, stored, 16, 48), map, dims(lead, 4, 32)), ps);
        Value[] planes = new Value[2];
        for (int h = 0; h < 2; h++) {
            Value nib =
                    h == 0
                            ? b.and(q, b.splatLike(q, 15))
                            : b.shiftRightLogical(q, b.splatLike(q, 4));
            Value shift =
                    b.reshape(
                            b.broadcastInDim(
                                    b.convert(
                                            b.constantI32(new int[] {h, 2 + h, 4 + h, 6 + h}, 4, 1),
                                            IntegerType.I8),
                                    new long[] {lead.length, lead.length + 1},
                                    dims(lead, 4, 32)),
                            ps);
            Value bit = b.and(b.shiftRightLogical(qh, shift), b.splatLike(qh, 1));
            Value full = b.or(nib, b.shiftLeft(bit, b.splatLike(bit, 4)));
            Value sc = b.reshape(b.sliceAxis(dm[0], hAxis, h, h + 1), small);
            Value mn = b.reshape(b.sliceAxis(dm[1], hAxis, h, h + 1), small);
            planes[h] =
                    b.sub(
                            b.mul(b.convert(full, FloatType.F32), expand(b, sc, ps)),
                            expand(b, mn, ps));
        }
        return planes;
    }

    /**
     * Q6_K planes, four of them ({@code k = 2a + c}), each {@code [L..., out, nb·4, 16]}: group
     * {@code 4b + 2h + s} holds the 16 elements {@code 128h + 64a + 32c + 16s + e} of block {@code
     * b} (as in {@link #q6_k}), which share the scale {@code sc[8h + 2k + s]}. Plane {@code k}
     * takes the nibble {@code a} of {@code ql[64h + 32c + 16s + e]} and the 2-bit field {@code 4a +
     * 2c} of {@code qh[32h + 16s + e]}: static shifts of i8 bytes. No iota, no concatenate. With
     * groups of 32 the two scales of a group make IREE decode {@code [.., 2, 16]} and reshape it
     * before the dot, which then reads a materialized f32 weight.
     */
    private static Value[] q6kPlanes(HloBuilder b, Value stored, long[] lead) {
        long[] out = Arrays.copyOf(lead, lead.length - 1); // [L..., out]
        long nb = lead[lead.length - 1];
        int m = out.length; // axis of nb; h is m + 1, c or k is m + 2
        long[] ps = dims(out, nb * 4, 16);
        long[] small = dims(out, nb * 4);
        Value ql = b.reshape(bytes(b, stored, 0, 128), dims(out, nb, 2, 2, 32)); // [h, c, 16s + e]
        Value qh = b.reshape(bytes(b, stored, 128, 192), ps); // [h, s, e]
        Value d = f16(b, stored, 208, lead); // [lead]
        Value sc = b.convert(bytes(b, stored, 192, 208), FloatType.F32); // [lead..., 16]
        // scales[.., b, h, k, s] = d · sc[8h + 2k + s]
        Value scales = b.reshape(b.mul(expand(b, d, dims(lead, 16)), sc), dims(out, nb, 2, 4, 2));
        // behind a barrier: IREE otherwise merges this product into the decode, whose axes it then
        // splits into (block, h, s), and the reshape back to groups stops the fusion
        scales = perBlock(b, null, scales).get(0);
        Value[] planes = new Value[4];
        for (int a = 0; a < 2; a++) {
            for (int c = 0; c < 2; c++) {
                int k = 2 * a + c;
                Value qlc = b.reshape(b.sliceAxis(ql, m + 2, c, c + 1), ps);
                Value nib =
                        a == 0
                                ? b.and(qlc, b.splatLike(qlc, 15))
                                : b.shiftRightLogical(qlc, b.splatLike(qlc, 4));
                Value hi =
                        b.and(
                                b.shiftRightLogical(qh, b.splatLike(qh, 4 * a + 2 * c)),
                                b.splatLike(qh, 3));
                Value q =
                        b.sub(b.or(nib, b.shiftLeft(hi, b.splatLike(hi, 4))), b.splatLike(hi, 32));
                Value sk = b.reshape(b.sliceAxis(scales, m + 2, k, k + 1), small);
                planes[k] = b.mul(b.convert(q, FloatType.F32), expand(b, sk, ps));
            }
        }
        return planes;
    }

    // ------------------------------------------------------------ decoders
    // Per-block values (f16 scales, unpacked 6-bit scales) go through an optimization_barrier:
    // computed once per block, not re-derived for every element of a fused decode loop.

    /**
     * Bound to false, the per-block values are not put behind an optimization_barrier (the gate
     * stays). XLA wants the barrier; IREE splits every tiled-projection iteration at it into two
     * command buffers with a blocking host wait between them (29k waits per Qwen4-35B decode
     * token). The copy of the loop's accumulator each iteration is not the barrier's doing: see
     * {@link Linear#BLOCKED_TILES}. {@link #planes} ignores it: its fusion needs the barrier.
     * Default true.
     */
    public static final ScopedValue<Boolean> SCALE_BARRIERS = ScopedValue.newInstance();

    /** Per-block values behind an optimization_barrier, each first gated ({@link #gated}). */
    private static List<Value> perBlock(HloBuilder b, Value gate, Value... values) {
        Value[] v = values.clone();
        for (int i = 0; i < v.length; i++) {
            v[i] = gated(b, gate, v[i]);
        }
        return SCALE_BARRIERS.orElse(true) ? b.optimizationBarrier(v) : List.of(v);
    }

    /** {@code gate ? 0 : v}; {@code v} when {@code gate} is null. */
    private static Value gated(HloBuilder b, Value gate, Value v) {
        return gate == null ? v : b.select(gate, b.splatLike(v, 0), v);
    }

    /** {@code [L..., nb, 34]}: f16 d, int8 qs[32]; v = q·d. */
    private static Value q8_0(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, 0, lead)).get(0);
        Value q = b.convert(bytes(b, raw, 2, 34), FloatType.F32);
        return b.mul(q, expand(b, d, dims(lead, 32)));
    }

    // Legacy 32-element blocks ({@code MatMul.getQ4_0 / getQ4_1 / getQ5_0 / getQ5_1}): element
    // (half, j) is the low (half = 0) or high nibble of qs[j]; Q5's fifth bit is bit 16·half + j of
    // the little-endian u32 qh.

    /** {@code [L..., nb, 18]}: f16 d, qs[16]; v = (q − 8)·d. */
    private static Value q4_0(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, 0, lead)).get(0);
        long[] es = dims(lead, 2, 16);
        Value q = b.sub(halves(b, bytes(b, raw, 2, 18), lead), i32(b, es, 8));
        return b.mul(b.convert(q, FloatType.F32), expand(b, d, es));
    }

    /** {@code [L..., nb, 20]}: f16 d, f16 m, qs[16]; v = d·q + m. */
    private static Value q4_1(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value[] dm =
                perBlock(b, gate, f16(b, raw, 0, lead), f16(b, raw, 2, lead)).toArray(Value[]::new);
        long[] es = dims(lead, 2, 16);
        Value q = b.convert(halves(b, bytes(b, raw, 4, 20), lead), FloatType.F32);
        return b.add(b.mul(expand(b, dm[0], es), q), expand(b, dm[1], es));
    }

    /** {@code [L..., nb, 22]}: f16 d, u32 qh, qs[16]; v = ((q | h<<4) − 16)·d. */
    private static Value q5_0(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, 0, lead)).get(0);
        long[] es = dims(lead, 2, 16);
        Value q = fifthBit(b, raw, 2, halves(b, bytes(b, raw, 6, 22), lead), lead);
        return b.mul(b.convert(b.sub(q, i32(b, es, 16)), FloatType.F32), expand(b, d, es));
    }

    /** {@code [L..., nb, 24]}: f16 d, f16 m, u32 qh, qs[16]; v = (q | h<<4)·d + m. */
    private static Value q5_1(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value[] dm =
                perBlock(b, gate, f16(b, raw, 0, lead), f16(b, raw, 2, lead)).toArray(Value[]::new);
        long[] es = dims(lead, 2, 16);
        Value q = fifthBit(b, raw, 4, halves(b, bytes(b, raw, 8, 24), lead), lead);
        return b.add(
                b.mul(b.convert(q, FloatType.F32), expand(b, dm[0], es)), expand(b, dm[1], es));
    }

    /**
     * {@code [L..., nb, 17]}: E8M0 exponent e, qs[16] of E2M1 codes; v = value(code)·2^(e−128) with
     * {@code Convert.dequantMxfp4}'s scale bits ({@code e < 2}: subnormal {@code 0x200000 << e},
     * else {@code (e − 1) << 23}).
     *
     * <p>Known XLA deviation (qxotic-e3f): for {@code e < 2} the scale is subnormal, and XLA CPU
     * flushes denormals, so the elements of those blocks that are below {@code FLT_MIN} decode to
     * zero where the interpreter keeps them. All such elements are at most {@code 12·2^-127} (about
     * 7.1e-38; the codes are twice the E2M1 values). Rescaling does not fix it: the product is
     * subnormal too. Accepted as below any dot-product significance; the bound is pinned by {@code
     * MxfpSubnormalTest#mxfp4SubnormalScalesStayBelowNormalRange}.
     */
    private static Value mxfp4(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value e = b.reshape(u8(b, bytes(b, raw, 0, 1)), lead);
        Value bits =
                b.select(
                        b.compare(HloBuilder.Cmp.LT, e, b.splatLike(e, 2)),
                        b.shiftLeft(b.splatLike(e, 0x00200000), e),
                        b.shiftLeft(b.sub(e, b.splatLike(e, 1)), b.splatLike(e, 23)));
        Value scale = perBlock(b, gate, b.bitcastConvert(bits, FloatType.F32)).get(0);
        long[] es = dims(lead, 2, 16);
        Value v = e2m1(b, halves(b, bytes(b, raw, 1, 17), lead));
        return b.mul(b.convert(v, FloatType.F32), expand(b, scale, es));
    }

    /**
     * {@code [L..., nb, 36]}: UE4M3 scales[4], then qs[32], 8 bytes per 16-element sub-block
     * (element {@code (s, half, j)}: low or high nibble of {@code qs[8s + j]}); v = value(code)·d_s
     * ({@code MatMul.getNvfp4}).
     */
    private static Value nvfp4(HloBuilder b, Value raw, long[] lead, Value gate) {
        long[] four = dims(lead, 4);
        Value x = u8(b, bytes(b, raw, 0, 4));
        Value d = perBlock(b, gate, ue4m3(b, x, four)).get(0);
        long[] es = dims(lead, 4, 2, 8);
        Value q = expand(b, b.reshape(u8(b, bytes(b, raw, 4, 36)), dims(lead, 4, 1, 8)), es);
        Value v = e2m1(b, nibble(b, q, lead.length + 1));
        return b.mul(b.convert(v, FloatType.F32), expand(b, d, es));
    }

    // Low-bit formats ({@code MatMul.getQ1_0 / getQ2 / getPtq1_0 / getTq1_0 / getTq2_0}): integer
    // codes, then one f32 multiply by the block's f16 scale (exact, as in the scalar decoders).

    /** {@code [L..., nb, 18]}: f16 d, sign bits[16] (LSB first); v = bit ? d : −d. */
    private static Value q1_0(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, 0, lead)).get(0);
        long[] es = dims(lead, 16, 8);
        Value q = expand(b, b.reshape(u8(b, bytes(b, raw, 2, 18)), dims(lead, 16, 1)), es);
        Value bit =
                b.and(
                        b.shiftRightLogical(q, b.iota(IntegerType.I32, lead.length + 1, es)),
                        i32(b, es, 1));
        Value de = expand(b, d, es);
        return b.select(b.compare(HloBuilder.Cmp.NE, bit, i32(b, es, 0)), de, b.neg(de));
    }

    /**
     * Q2_0 ({@code qk} 64) / PQ2_0 (128): {@code [L..., nb, 2 + qk/4]}: f16 d, 2-bit codes LSB
     * first (element {@code 4j + c}: bits {@code 2c, 2c+1} of byte {@code j}); v = (code − 1)·d.
     */
    private static Value q2(HloBuilder b, Value raw, long[] lead, int qk, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, 0, lead)).get(0);
        long[] es = dims(lead, qk / 4, 4);
        Value q =
                expand(
                        b,
                        b.reshape(u8(b, bytes(b, raw, 2, 2 + qk / 4)), dims(lead, qk / 4, 1)),
                        es);
        Value shift = b.mul(b.iota(IntegerType.I32, lead.length + 1, es), i32(b, es, 2));
        Value code = b.and(b.shiftRightLogical(q, shift), i32(b, es, 3));
        return b.mul(b.convert(b.sub(code, i32(b, es, 1)), FloatType.F32), expand(b, d, es));
    }

    /**
     * {@code [L..., nb, 66]}: 2-bit codes[64], f16 d; element {@code (h, s, j)} = {@code 128h + 32s
     * + j} is bits {@code 2s, 2s+1} of byte {@code 32h + j}; v = (code − 1)·d.
     */
    private static Value tq2_0(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, 64, lead)).get(0);
        long[] es = dims(lead, 2, 4, 32);
        Value q = expand(b, b.reshape(u8(b, bytes(b, raw, 0, 64)), dims(lead, 2, 1, 32)), es);
        Value shift = b.mul(b.iota(IntegerType.I32, lead.length + 1, es), i32(b, es, 2));
        Value code = b.and(b.shiftRightLogical(q, shift), i32(b, es, 3));
        return b.mul(b.convert(b.sub(code, i32(b, es, 1)), FloatType.F32), expand(b, d, es));
    }

    /**
     * Base-3 packed blocks (TQ1_0, PTQ1_0): stages {@code {at, c, n}} of {@code c} bytes holding
     * {@code n} trits each, element {@code n'·c + m} of a stage = trit {@code n'} of byte {@code
     * m}: {@code q = (byte·3^n') & 255}, trit {@code (3q) >> 8}; v = (trit − 1)·d, f16 d at {@code
     * dAt}. The stages are concatenated in element order.
     */
    private static Value ternary(
            HloBuilder b, Value raw, long[] lead, int dAt, int[][] stages, Value gate) {
        Value d = perBlock(b, gate, f16(b, raw, dAt, lead)).get(0);
        int[] pow3 = {1, 3, 9, 27, 81};
        Value[] parts = new Value[stages.length];
        long total = 0;
        for (int s = 0; s < stages.length; s++) {
            int at = stages[s][0], c = stages[s][1], n = stages[s][2];
            long[] es = dims(lead, n, c);
            Value q = expand(b, b.reshape(u8(b, bytes(b, raw, at, at + c)), dims(lead, 1, c)), es);
            Value p =
                    b.broadcastInDim(
                            b.constantI32(Arrays.copyOf(pow3, n), n), new long[] {lead.length}, es);
            Value t = b.and(b.mul(q, p), i32(b, es, 255));
            t = b.shiftRightLogical(b.mul(t, i32(b, es, 3)), i32(b, es, 8));
            parts[s] = b.reshape(b.sub(t, i32(b, es, 1)), dims(lead, (long) n * c));
            total += (long) n * c;
        }
        long[] es = dims(lead, total);
        Value trit = b.concatenate(lead.length, parts);
        return b.mul(b.convert(trit, FloatType.F32), expand(b, d, es));
    }

    /**
     * {@code MatMul.ue4m3ToFp32} on i32 codes {@code x}, bit 7 ignored ({@code x & 0x7F}, as its
     * table does): 0 for {@code x & 0x7F ∈ {0, 0x7F}}; else with {@code e = (x >> 3) & 15}, {@code
     * m = x & 7}: {@code (1 + m/8)·2^(e−8)} (normal) or {@code m·2^−10}. Every step is exact in
     * f32, so building the normal value's bits directly gives the same float.
     */
    private static Value ue4m3(HloBuilder b, Value code, long[] shape) {
        Value x = b.and(code, i32(b, shape, 0x7F));
        Value e = b.and(b.shiftRightLogical(x, i32(b, shape, 3)), i32(b, shape, 15));
        Value m = b.and(x, i32(b, shape, 7));
        Value normal =
                b.bitcastConvert(
                        b.or(
                                b.shiftLeft(b.add(e, i32(b, shape, 119)), i32(b, shape, 23)),
                                b.shiftLeft(m, i32(b, shape, 20))),
                        FloatType.F32);
        Value sub =
                b.mul(
                        b.convert(m, FloatType.F32),
                        b.constant(TensorType.of(FloatType.F32, shape), 0x1p-10));
        Value v = b.select(b.compare(HloBuilder.Cmp.EQ, e, i32(b, shape, 0)), sub, normal);
        Value zero =
                b.or(
                        b.compare(HloBuilder.Cmp.EQ, x, i32(b, shape, 0)),
                        b.compare(HloBuilder.Cmp.EQ, x, i32(b, shape, 0x7F)));
        return b.select(zero, b.constant(TensorType.of(FloatType.F32, shape), 0), v);
    }

    /**
     * E2M1 codes (i32 {@code 0..15}) as their integer values {@code ±{0,1,2,3,4,6,8,12}}: {@code c
     * = code & 7} is itself below 4, else {@code (2 + (c & 1)) << ((c >> 1) − 1)}; bit 3 is the
     * sign.
     */
    private static Value e2m1(HloBuilder b, Value code) {
        long[] s = HloBuilder.dims(code);
        Value c = b.and(code, i32(b, s, 7));
        Value big =
                b.shiftLeft(
                        b.add(b.and(c, i32(b, s, 1)), i32(b, s, 2)),
                        b.sub(b.shiftRightLogical(c, i32(b, s, 1)), i32(b, s, 1)));
        Value mag = b.select(b.compare(HloBuilder.Cmp.LT, c, i32(b, s, 4)), c, big);
        Value negative = b.compare(HloBuilder.Cmp.NE, b.and(code, i32(b, s, 8)), i32(b, s, 0));
        return b.select(negative, b.neg(mag), mag);
    }

    /** Nibble bytes {@code [L..., nb, 16]} → {@code [L..., nb, 2, 16]} (i32): low, then high. */
    private static Value halves(HloBuilder b, Value qs, long[] lead) {
        long[] es = dims(lead, 2, 16);
        Value q = expand(b, b.reshape(u8(b, qs), dims(lead, 1, 16)), es);
        return nibble(b, q, lead.length);
    }

    /**
     * {@code q | bit(16·half + j of the u32 at byte at) << 4}, {@code q} {@code [L..., nb, 2, 16]}.
     */
    private static Value fifthBit(HloBuilder b, Value raw, long at, Value q, long[] lead) {
        long[] es = dims(lead, 2, 16);
        Value qh = u8(b, bytes(b, raw, at, at + 1));
        for (int k = 1; k < 4; k++) {
            Value next = u8(b, bytes(b, raw, at + k, at + k + 1));
            qh = b.or(qh, b.shiftLeft(next, b.splatLike(next, 8 * k)));
        }
        qh = expand(b, b.reshape(qh, dims(lead, 1, 1)), es);
        Value bit =
                b.add(
                        b.mul(b.iota(IntegerType.I32, lead.length, es), i32(b, es, 16)),
                        b.iota(IntegerType.I32, lead.length + 1, es));
        Value hi = b.and(b.shiftRightLogical(qh, bit), i32(b, es, 1));
        return b.or(q, b.shiftLeft(hi, i32(b, es, 4)));
    }

    /**
     * {@code [L..., nb, 144]}: f16 d, f16 dmin, 6-bit scales/mins[12], nibbles qs[128]. Element
     * {@code (g, half, e)} is the low ({@code half = 0}) or high nibble of byte {@code 32g + e}, in
     * sub-block {@code 2g + half}; v = d·sc·q − dmin·mn.
     */
    private static Value q4_k(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value[] dm = scalesAndMins(b, raw, lead, gate);
        return kQuant(b, nibblePairs(b, bytes(b, raw, 16, 144), lead), dm, lead);
    }

    /**
     * {@code [L..., nb, 176]}: Q4_K plus qh[32] at 16, nibbles at 48; the fifth bit of element
     * {@code (g, half, e)} is bit {@code 2g + half} of {@code qh[e]}.
     */
    private static Value q5_k(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value[] dm = scalesAndMins(b, raw, lead, gate);
        Value q = nibblePairs(b, bytes(b, raw, 48, 176), lead);
        long[] es = dims(lead, 4, 2, 32);
        Value qh = expand(b, b.reshape(u8(b, bytes(b, raw, 16, 48)), dims(lead, 1, 1, 32)), es);
        Value j =
                b.add(
                        b.mul(b.iota(IntegerType.I32, lead.length, es), i32(b, es, 2)),
                        b.iota(IntegerType.I32, lead.length + 1, es));
        Value hi = b.and(b.shiftRightLogical(qh, j), i32(b, es, 1));
        return kQuant(b, b.or(q, b.shiftLeft(hi, i32(b, es, 4))), dm, lead);
    }

    /**
     * {@code [L..., nb, 210]}: ql[128], qh[64], int8 scales[16], f16 d. Element {@code (h, a, c,
     * half, e)} = {@code 128h + 32k + 16·half + e} with {@code k = 2a + c} takes the low ({@code a
     * = 0}) or high nibble of {@code ql[64h + 32c + 16·half + e]} and bits {@code 2k, 2k+1} of
     * {@code qh[32h + 16·half + e]}; its scale is {@code sc[8h + 2k + half]}; v = d·sc·(q − 32).
     *
     * <p>Decoded over {@code [L..., nb, h, a, c, 32]} ({@code half} and {@code e} merged,
     * contiguous in ql and qh), the scale broadcast to {@code [.., 2, 16]} and merged likewise, so
     * the innermost loop of a fused decode runs over 32 elements: over 16, LLVM fully unrolls it
     * before vectorizing and XLA CPU's decode stays scalar. The 2-bit fields of qh are one
     * broadcast and one shift by an iota {@code 4a + 2c} (no concatenate: on IREE, one dispatch per
     * field). Qwen4-35B's 512 × 2048 expert on XLA CPU: decode + dot 0.90 → 0.42 ms (with the
     * concatenate; the iota form is not yet timed on XLA).
     */
    private static Value q6_k(HloBuilder b, Value raw, long[] lead, Value gate) {
        long[] es = dims(lead, 2, 2, 2, 2, 16);
        long[] e32 = dims(lead, 2, 2, 2, 32);
        int h = lead.length;
        Value ql = expand(b, b.reshape(u8(b, bytes(b, raw, 0, 128)), dims(lead, 2, 1, 2, 32)), e32);
        Value nib = nibble(b, ql, h + 1);
        // qh broadcast over (a, c), each element shifted by its own 2k = 4a + 2c: no concatenate of
        // the four 2-bit fields (IREE made one dispatch per field, each a slow memcpy)
        Value qh =
                expand(b, b.reshape(u8(b, bytes(b, raw, 128, 192)), dims(lead, 2, 1, 1, 32)), e32);
        Value shift =
                b.add(
                        b.mul(b.iota(IntegerType.I32, h + 1, e32), i32(b, e32, 4)),
                        b.mul(b.iota(IntegerType.I32, h + 2, e32), i32(b, e32, 2)));
        Value hi = b.and(b.shiftRightLogical(qh, shift), i32(b, e32, 3));
        Value q = b.sub(b.or(nib, b.shiftLeft(hi, i32(b, e32, 4))), i32(b, e32, 32));
        Value d = f16(b, raw, 208, lead);
        Value sc = b.convert(bytes(b, raw, 192, 208), FloatType.F32);
        Value s = b.mul(expand(b, d, dims(lead, 16)), sc);
        s = perBlock(b, gate, b.reshape(s, dims(lead, 2, 2, 2, 2))).get(0);
        Value s32 = b.reshape(expand(b, s, es), e32);
        return b.reshape(b.mul(b.convert(q, FloatType.F32), s32), es);
    }

    /** The k-quant {@code (d·sc, dmin·mn)} per sub-block, {@code [L..., nb, 4, 2]} each. */
    private static Value[] scalesAndMins(HloBuilder b, Value raw, long[] lead, Value gate) {
        Value s = u8(b, bytes(b, raw, 4, 16));
        int axis = lead.length;
        Value a = b.sliceAxis(s, axis, 0, 4);
        Value m = b.sliceAxis(s, axis, 4, 8);
        Value c = b.sliceAxis(s, axis, 8, 12);
        long[] four = dims(lead, 4);
        Value hiA = b.shiftLeft(b.shiftRightLogical(a, i32(b, four, 6)), i32(b, four, 4));
        Value hiM = b.shiftLeft(b.shiftRightLogical(m, i32(b, four, 6)), i32(b, four, 4));
        // scales 0..3 are a & 63, 4..7 are (c & 15) | hiA; mins likewise: the two halves are
        // merged with constant 0/1 masks, not concatenated (no concatenate on the decode path)
        Value sc =
                halvesMerged(
                        b, lead, b.and(a, i32(b, four, 63)), b.or(b.and(c, i32(b, four, 15)), hiA));
        Value mn =
                halvesMerged(
                        b,
                        lead,
                        b.and(m, i32(b, four, 63)),
                        b.or(b.shiftRightLogical(c, i32(b, four, 4)), hiM));
        long[] eight = dims(lead, 8);
        Value d = expand(b, f16(b, raw, 0, lead), eight);
        Value dmin = expand(b, f16(b, raw, 2, lead), eight);
        long[] pairs = dims(lead, 4, 2);
        return perBlock(
                        b,
                        gate,
                        b.reshape(b.mul(d, b.convert(sc, FloatType.F32)), pairs),
                        b.reshape(b.mul(dmin, b.convert(mn, FloatType.F32)), pairs))
                .toArray(Value[]::new);
    }

    /**
     * {@code [L..., 4]} first half and {@code [L..., 4]} second half, as {@code [L..., 8]} (first
     * half at 0..3): each half is broadcast to {@code [L..., 2, 4]} and multiplied by a constant
     * 1/0 (resp. 0/1) mask of shape {@code [2, 1]}, then summed and merged. Exact for small
     * integers.
     */
    private static Value halvesMerged(HloBuilder b, long[] lead, Value first, Value second) {
        long[] two = dims(lead, 2, 4);
        long[] map = new long[lead.length + 1];
        long[] maskMap = {lead.length, lead.length + 1};
        for (int i = 0; i < lead.length; i++) {
            map[i] = i;
        }
        map[lead.length] = lead.length + 1;
        Value f = b.broadcastInDim(first, map, two);
        Value g = b.broadcastInDim(second, map, two);
        Value m0 = b.broadcastInDim(b.constantI32(new int[] {1, 0}, 2, 1), maskMap, two);
        Value m1 = b.broadcastInDim(b.constantI32(new int[] {0, 1}, 2, 1), maskMap, two);
        return b.reshape(b.add(b.mul(f, m0), b.mul(g, m1)), dims(lead, 8));
    }

    /** Nibble bytes {@code [L..., nb, 128]} → {@code [L..., nb, 4, 2, 32]} (i32). */
    private static Value nibblePairs(HloBuilder b, Value qs, long[] lead) {
        long[] es = dims(lead, 4, 2, 32);
        Value q = expand(b, b.reshape(u8(b, qs), dims(lead, 4, 1, 32)), es);
        return nibble(b, q, lead.length + 1);
    }

    /** The low (index 0 along {@code axis}) or high (index 1) nibble of each byte of {@code q}. */
    private static Value nibble(HloBuilder b, Value q, int axis) {
        long[] shape = HloBuilder.dims(q);
        Value shift = b.mul(b.iota(IntegerType.I32, axis, shape), i32(b, shape, 4));
        return b.and(b.shiftRightLogical(q, shift), i32(b, shape, 15));
    }

    /** {@code q·dl − ml}, {@code q} {@code [L..., nb, 4, 2, 32]} (i32): multiply, then subtract. */
    private static Value kQuant(HloBuilder b, Value q, Value[] dm, long[] lead) {
        long[] es = dims(lead, 4, 2, 32);
        return b.sub(
                b.mul(b.convert(q, FloatType.F32), expand(b, dm[0], es)), expand(b, dm[1], es));
    }

    // ------------------------------------------------------------ helpers

    /** Bytes {@code [from, to)} of every block, {@code [L..., nb, to-from]} i8. */
    private static Value bytes(HloBuilder b, Value raw, long from, long to) {
        return b.sliceAxis(raw, HloBuilder.type(raw).rank() - 1, from, to);
    }

    /** i8 → i32 in {@code 0..255}. */
    private static Value u8(HloBuilder b, Value v) {
        Value w = b.convert(v, IntegerType.I32);
        return b.and(w, b.splatLike(w, 255));
    }

    /** The little-endian f16 at byte {@code at} of every block, as f32 {@code [L..., nb]}. */
    private static Value f16(HloBuilder b, Value raw, long at, long[] lead) {
        Value lo = u8(b, bytes(b, raw, at, at + 1));
        Value hi = u8(b, bytes(b, raw, at + 1, at + 2));
        Value bits = b.or(lo, b.shiftLeft(hi, b.splatLike(hi, 8)));
        Value h = b.bitcastConvert(b.convert(bits, IntegerType.unsigned(16)), FloatType.F16);
        return b.reshape(b.convert(h, FloatType.F32), lead);
    }

    /**
     * {@code v} ({@code [L..., nb]} or {@code [L..., nb, n]}) broadcast to {@code shape} on its
     * leading axes.
     */
    private static Value expand(HloBuilder b, Value v, long[] shape) {
        int rank = HloBuilder.type(v).rank();
        long[] map = new long[rank];
        for (int i = 0; i < rank; i++) {
            map[i] = i;
        }
        return b.broadcastInDim(v, map, shape);
    }

    private static Value i32(HloBuilder b, long[] shape, int value) {
        return b.constant(TensorType.of(IntegerType.I32, shape), value);
    }

    private static long[] dims(long[] lead, long... tail) {
        long[] d = Arrays.copyOf(lead, lead.length + tail.length);
        System.arraycopy(tail, 0, d, lead.length, tail.length);
        return d;
    }
}
