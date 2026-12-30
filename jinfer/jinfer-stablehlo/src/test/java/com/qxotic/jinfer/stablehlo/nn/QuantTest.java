package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * Plan §4.2: every in-program decoder against {@code Convert.copyToF32} on random blocks, bit for
 * bit (interpreter, f32).
 */
public class QuantTest {

    /** Random blocks whose f16 fields are finite scales of either sign. */
    public static byte[] randomBlocks(Quant.Format f, long blocks, Random r) {
        return randomBlocks(f, blocks, r, Float.NaN);
    }

    /**
     * Random blocks; with a finite {@code magnitude}, block scales are set so the decoded values
     * stay within about {@code ±magnitude}.
     */
    public static byte[] randomBlocks(Quant.Format f, long blocks, Random r, float magnitude) {
        float range =
                switch (f) {
                    case Q8_0 -> 127f;
                    case Q4_0 -> 8f;
                    case Q4_1 -> 15f;
                    case Q5_0 -> 16f;
                    case Q5_1 -> 31f;
                    case MXFP4, NVFP4 -> 12f;
                    case Q4_K -> 63f * 15;
                    case Q5_K -> 63f * 31;
                    case Q6_K -> 127f * 32;
                    case Q2_0, PQ2_0, TQ2_0 -> 2f;
                    default -> 1f;
                };
        byte[] q = new byte[Math.toIntExact(blocks * f.blockBytes())];
        r.nextBytes(q);
        int[] halves =
                switch (f) {
                    case Q8_0, Q4_0, Q5_0, Q1_0, Q2_0, PQ2_0 -> new int[] {0};
                    case PTQ1_0 -> new int[] {26};
                    case TQ1_0 -> new int[] {52};
                    case TQ2_0 -> new int[] {64};
                    case Q4_1, Q5_1 -> new int[] {0, 2};
                    case Q4_K, Q5_K -> new int[] {0, 2};
                    case Q6_K -> new int[] {208};
                    default -> new int[0];
                };
        for (long blk = 0; blk < blocks; blk++) {
            int p0 = Math.toIntExact(blk * f.blockBytes());
            if (f == Quant.Format.MXFP4 && !Float.isNaN(magnitude)) {
                // E8M0: scale 2^(e − 128)
                int e = 128 + Math.getExponent(magnitude / range) - r.nextInt(2);
                q[p0] = (byte) Math.clamp(e, 0, 254);
            }
            if (f == Quant.Format.NVFP4) {
                for (int sub = 0; sub < 4; sub++) {
                    // UE4M3 normal (1 + m/8)·2^(e − 8); random: any e in 1..14
                    int e =
                            Float.isNaN(magnitude)
                                    ? 1 + r.nextInt(14)
                                    : Math.clamp(
                                            8 + Math.getExponent(magnitude / range) - r.nextInt(2),
                                            1,
                                            14);
                    q[p0 + sub] = (byte) (e << 3 | r.nextInt(8) | (r.nextInt(8) == 0 ? 0x80 : 0));
                }
                if (Float.isNaN(magnitude)) { // also the special codes: zero, subnormal, 0x7F
                    q[p0] =
                            (byte)
                                    (blk % 4 == 0
                                            ? 0
                                            : blk % 4 == 1 ? 0x7F : blk % 4 == 2 ? 5 : 0xFF);
                }
            }
            for (int at : halves) {
                float scale =
                        Float.isNaN(magnitude)
                                ? (r.nextFloat() * 0.05f + 1e-4f) * (r.nextBoolean() ? 1 : -1)
                                : magnitude
                                        / range
                                        * (0.5f + 0.5f * r.nextFloat())
                                        * (at == 2 ? 0.5f : 1f);
                short h = Float.floatToFloat16(scale);
                int p = Math.toIntExact(blk * f.blockBytes() + at);
                q[p] = (byte) h;
                q[p + 1] = (byte) (h >> 8);
            }
        }
        return q;
    }

    public static DataType dataType(Quant.Format f) {
        return switch (f) {
            case F32, F16, BF16 -> throw new IllegalArgumentException(f.name());
            default -> f.dataType();
        };
    }

    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"F32", "F16", "BF16"},
            mode = EnumSource.Mode.EXCLUDE)
    void dequantIsBitExact(Quant.Format f) {
        long[] logical = {2, 3, 2L * f.elementsPerBlock()};
        long n = logical[0] * logical[1] * logical[2];
        long blocks = n / f.elementsPerBlock();
        byte[] raw = randomBlocks(f, blocks, new Random(f.ordinal() * 31L + 7));

        TensorType st = Quant.storage(f, logical);
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        fn.returns(Quant.dequant(fn.body(), f, fn.arg("w", st)));
        Program p = m.build();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
        Object out = Hlo.run(p, "main", Tensor.of(new DenseElementsAttr(st, raw, false))).get(0);
        assertArrayEquals(logical, ((Tensor) out).type().dims());
        float[] actual = Hlo.toFloats(out);

        float[] expected = new float[Math.toIntExact(n)];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment src = arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
            MemorySegment dst = arena.allocate(4 * n, 64);
            MemoryView<MemorySegment> sv = Views.wrap(src, dataType(f), Shape.flat(blocks));
            MemoryView<MemorySegment> dv = Views.wrap(dst, DataType.FP32, Shape.flat(n));
            Convert.copyToF32(sv, 0, dv, 0, Math.toIntExact(n));
            MemorySegment.copy(
                    dst, java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, expected, 0, expected.length);
        }
        int[] e = new int[expected.length], a = new int[actual.length];
        for (int i = 0; i < e.length; i++) {
            e[i] = Float.floatToIntBits(expected[i]);
            a[i] = Float.floatToIntBits(actual[i]);
        }
        if (!Arrays.equals(e, a)) {
            for (int i = 0; i < e.length; i++) {
                assertEquals(expected[i], actual[i], f + " element " + i);
            }
        }
    }

    /**
     * The K-quant decoders concatenate for XLA CPU, which decodes slower without, and do not under
     * {@link Quant#CONCAT_FREE}: IREE makes a dispatch per concatenate.
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q5_K", "Q6_K"})
    void kQuantDecodeConcatenatesUnlessConcatFree(Quant.Format f) {
        org.junit.jupiter.api.Assertions.assertTrue(
                decodeText(f).contains("stablehlo.concatenate"), f + " XLA form");
        String free = ScopedValue.where(Quant.CONCAT_FREE, true).call(() -> decodeText(f));
        org.junit.jupiter.api.Assertions.assertFalse(
                free.contains("stablehlo.concatenate"), f + " IREE form concatenates");
    }

    private static String decodeText(Quant.Format f) {
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        TensorType st = Quant.storage(f, new long[] {2, 3, 256});
        fn.returns(Quant.dequant(fn.body(), f, fn.arg("w", st)));
        return com.qxotic.jota.stablehlo.text.MlirPrinter.print(m.build());
    }

    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q8_0", "Q4_K", "Q6_K"})
    void scaleBarriersCanBeDropped(Quant.Format f) throws Exception {
        long[] logical = {2, 3, 2L * f.elementsPerBlock()};
        long blocks = 6 * logical[2] / f.elementsPerBlock();
        byte[] raw = randomBlocks(f, blocks, new Random(11));
        TensorType st = Quant.storage(f, logical);
        float[][] outs = new float[2][];
        String[] text = new String[2];
        for (int k = 0; k < 2; k++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            boolean barriers = k == 0;
            java.util.function.Supplier<com.qxotic.jota.stablehlo.ir.Value> mk =
                    () -> Quant.dequant(fn.body(), f, fn.arg("w", st));
            fn.returns(ScopedValue.where(Quant.SCALE_BARRIERS, barriers).call(mk::get));
            Program p = m.build();
            text[k] = com.qxotic.jota.stablehlo.text.MlirPrinter.print(p);
            outs[k] =
                    Hlo.toFloats(
                            Hlo.run(p, "main", Tensor.of(new DenseElementsAttr(st, raw, false)))
                                    .get(0));
        }
        org.junit.jupiter.api.Assertions.assertTrue(text[0].contains("optimization_barrier"));
        org.junit.jupiter.api.Assertions.assertFalse(text[1].contains("optimization_barrier"));
        assertArrayEquals(outs[0], outs[1]);
    }

    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"F32", "F16", "BF16"},
            mode = EnumSource.Mode.EXCLUDE)
    void storageKeepsTheGgufBytes(Quant.Format f) {
        TensorType t = Quant.storage(f, 5, 4L * f.elementsPerBlock());
        assertArrayEquals(new long[] {5, 4, f.blockBytes()}, t.dims());
    }

    /**
     * {@link Linear#applyTiled}: the row-tiled decode + dot equals the dequantized weight's
     * product, for block and float formats.
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q6_K", "Q8_0", "BF16"})
    void tiledProductMatchesDequantThenDot(Quant.Format f) {
        long out = 48, in = 2L * Math.max(f.elementsPerBlock(), 32);
        int rows = 3;
        Random r = new Random(5);
        TensorType st = Quant.storage(f, out, in);
        byte[] raw =
                f.isBlock()
                        ? randomBlocks(f, out * in / f.elementsPerBlock(), r)
                        : bf16Bytes(r, out * in);
        float[] x = new float[Math.toIntExact(rows * in)];
        for (int i = 0; i < x.length; i++) {
            x[i] = r.nextFloat() * 2 - 1;
        }
        TensorType xt = TensorType.of(com.qxotic.jota.stablehlo.type.FloatType.F32, rows, in);
        float[][] y = new float[2][];
        for (int v = 0; v < 2; v++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            var w = fn.arg("w", st);
            var xv = fn.arg("x", xt);
            var b = fn.body();
            fn.returns(
                    v == 0
                            ? Linear.apply(b, xv, Quant.dequant(b, f, w))
                            : Linear.applyTiled(b, xv, f, w, 16));
            Program p = m.build();
            Hlo.assertVerifies(p);
            y[v] =
                    Hlo.toFloats(
                            Hlo.run(
                                            p,
                                            "main",
                                            Tensor.of(new DenseElementsAttr(st, raw, false)),
                                            Hlo.f32(x, rows, in))
                                    .get(0));
        }
        Hlo.assertClose(y[0], y[1], 1e-5, 1e-5);
    }

    /** {@link Linear#BLOCKED_TILES}: the two nested tile loops give the single loop's bits. */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q6_K"})
    void blockedTilesMatchOneLoop(Quant.Format f) {
        long out = 2 * Linear.MIN_BLOCKED_TILES, in = 256;
        int rows = 2;
        Random r = new Random(7);
        TensorType st = Quant.storage(f, out, in);
        byte[] raw = randomBlocks(f, out * in / f.elementsPerBlock(), r);
        float[] x = new float[Math.toIntExact(rows * in)];
        for (int i = 0; i < x.length; i++) {
            x[i] = r.nextFloat() * 2 - 1;
        }
        TensorType xt = TensorType.of(com.qxotic.jota.stablehlo.type.FloatType.F32, rows, in);
        float[][] y = new float[2][];
        for (int v = 0; v < 2; v++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            var w = fn.arg("w", st);
            var xv = fn.arg("x", xt);
            var b = fn.body();
            fn.returns(
                    ScopedValue.where(Linear.BLOCKED_TILES, v == 1)
                            .call(() -> Linear.applyTiled(b, xv, f, w, 2)));
            Program p = m.build();
            Hlo.assertVerifies(p);
            assertEquals(1 + v, MlirPrinter.print(p).split("stablehlo\\.while").length - 1);
            y[v] =
                    Hlo.toFloats(
                            Hlo.run(
                                            p,
                                            "main",
                                            Tensor.of(new DenseElementsAttr(st, raw, false)),
                                            Hlo.f32(x, rows, in))
                                    .get(0));
        }
        assertArrayEquals(y[0], y[1]);
    }

    @Test
    void blockRowsSplitsLongLoopsNearTheSquareRoot() {
        assertEquals(97 * 32, Linear.blockRows(248320, 32));
        assertEquals(24 * 32, Linear.blockRows(12288, 32));
        assertEquals(2048, Linear.blockRows(2048, 32));
        assertEquals(257 * 32, Linear.blockRows(257 * 32, 32)); // prime: one loop
    }

    /**
     * {@link Linear#applyPlanes} over {@link Quant#planes} (the decode fused into the plane dot)
     * equals the dequantized weight's product.
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q5_K", "Q6_K"})
    void planesProductMatchesDequantThenDot(Quant.Format f) {
        long out = 48, in = 2 * 256;
        int rows = 3;
        Random r = new Random(9);
        TensorType st = Quant.storage(f, out, in);
        byte[] raw = randomBlocks(f, out * in / f.elementsPerBlock(), r);
        float[] x = new float[Math.toIntExact(rows * in)];
        for (int i = 0; i < x.length; i++) {
            x[i] = r.nextFloat() * 2 - 1;
        }
        TensorType xt = TensorType.of(com.qxotic.jota.stablehlo.type.FloatType.F32, rows, in);
        float[][] y = new float[2][];
        for (int v = 0; v < 2; v++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            var w = fn.arg("w", st);
            var xv = fn.arg("x", xt);
            var b = fn.body();
            fn.returns(
                    v == 0
                            ? Linear.apply(b, xv, Quant.dequant(b, f, w))
                            : Linear.applyPlanes(b, xv, Quant.planes(b, f, w)));
            Program p = m.build();
            Hlo.assertVerifies(p);
            y[v] =
                    Hlo.toFloats(
                            Hlo.run(
                                            p,
                                            "main",
                                            Tensor.of(new DenseElementsAttr(st, raw, false)),
                                            Hlo.f32(x, rows, in))
                                    .get(0));
        }
        Hlo.assertClose(y[0], y[1], 1e-4, 1e-4);
    }

    /**
     * {@link Linear#batchedPlanes}: per batch element, the planes' product equals the dequantized
     * stack's batched dot.
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q5_K", "Q6_K"})
    void batchedPlanesMatchDequantThenBatchedDot(Quant.Format f) {
        long g = 3, out = 4, in = 512, rows = 2;
        Random r = new Random(13);
        TensorType st = Quant.storage(f, new long[] {g, out, in});
        byte[] raw = randomBlocks(f, g * out * in / f.elementsPerBlock(), r, 0.05f);
        float[] x = new float[Math.toIntExact(g * rows * in)];
        for (int i = 0; i < x.length; i++) {
            x[i] = r.nextFloat() * 2 - 1;
        }
        TensorType xt = TensorType.of(com.qxotic.jota.stablehlo.type.FloatType.F32, g, rows, in);
        float[][] y = new float[2][];
        for (int v = 0; v < 2; v++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            var w = fn.arg("w", st);
            var xv = fn.arg("x", xt);
            var b = fn.body();
            fn.returns(
                    v == 0
                            ? b.dotGeneral(
                                    Quant.dequant(b, f, w),
                                    xv,
                                    new long[] {0},
                                    new long[] {0},
                                    new long[] {2},
                                    new long[] {2})
                            : Linear.batchedPlanes(b, xv, Quant.planes(b, f, w)));
            Program p = m.build();
            Hlo.assertVerifies(p);
            y[v] =
                    Hlo.toFloats(
                            Hlo.run(
                                            p,
                                            "main",
                                            Tensor.of(new DenseElementsAttr(st, raw, false)),
                                            Hlo.f32(x, g, rows, in))
                                    .get(0));
        }
        Hlo.assertClose(y[0], y[1], 1e-4, 1e-4);
    }

    /**
     * The K-quant planes have no concatenate and no iota: the scale unpack merges its halves with
     * constant masks, and the fifth bit is a static shift.
     */
    @org.junit.jupiter.api.Test
    void kQuantPlanesHaveNoConcatenateOrIota() {
        for (Quant.Format f : new Quant.Format[] {Quant.Format.Q4_K, Quant.Format.Q5_K}) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            TensorType st = Quant.storage(f, 8, 512);
            var b = fn.body();
            fn.returns(Quant.planes(b, f, fn.arg("w", st))[1]);
            String text = com.qxotic.jota.stablehlo.text.MlirPrinter.print(m.build());
            org.junit.jupiter.api.Assertions.assertEquals(
                    0, count(text, "stablehlo.concatenate"), f + " planes concatenate");
            org.junit.jupiter.api.Assertions.assertFalse(
                    text.contains("stablehlo.iota"), f + " planes use iota");
        }
    }

    /**
     * The planes are one per scale, {@code [out, nb, w]}, decoded from slices of the stored bytes:
     * no i8 value is reshaped (IREE copies the bytes in a dispatch of their own) or broadcast (the
     * reshape left before the dot makes IREE materialize the f32 plane).
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q5_K", "Q6_K"})
    void planesDecodeSlicesOfTheStoredBytes(Quant.Format f) {
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        var b = fn.body();
        var planes = Quant.planes(b, f, fn.arg("w", Quant.storage(f, 8, 512)));
        int n = f == Quant.Format.Q6_K ? 16 : 8;
        assertEquals(n, planes.length);
        for (var p : planes) {
            assertArrayEquals(
                    new long[] {8, 2, 256 / n},
                    com.qxotic.jinfer.stablehlo.build.HloBuilder.dims(p));
        }
        fn.returns(planes);
        String shape = "x" + 256 / n + "xi8>";
        for (String line : MlirPrinter.print(m.build()).split("\n")) {
            if (line.contains("stablehlo.reshape") || line.contains("broadcast_in_dim")) {
                org.junit.jupiter.api.Assertions.assertFalse(line.contains(shape), line);
            }
        }
    }

    /**
     * The planes are the same program with {@link Quant#SCALE_BARRIERS} false: without the barrier
     * IREE no longer fuses the Q6_K decode into the dot.
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q5_K", "Q6_K"})
    void planesKeepTheirScaleBarrier(Quant.Format f) throws Exception {
        String[] text = new String[2];
        for (int k = 0; k < 2; k++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            var w = fn.arg("w", Quant.storage(f, 8, 512));
            var x = fn.arg("x", Hlo.f32(new float[512], 1, 512).type());
            var b = fn.body();
            fn.returns(
                    ScopedValue.where(Quant.SCALE_BARRIERS, k == 0)
                            .call(() -> Linear.applyPlanes(b, x, Quant.planes(b, f, w))));
            text[k] = MlirPrinter.print(m.build());
        }
        assertEquals(1, count(text[1], "stablehlo.optimization_barrier"));
        assertEquals(text[0], text[1]);
    }

    private static int count(String text, String op) {
        int n = 0;
        for (int i = text.indexOf(op); i >= 0; i = text.indexOf(op, i + 1)) {
            n++;
        }
        return n;
    }

    /** The Q6_K planes have no concatenate and no i32 iota: the IREE bit-extend form. */
    @org.junit.jupiter.api.Test
    void q6kPlanesHaveNoConcatenateOrIota() {
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        TensorType st = Quant.storage(Quant.Format.Q6_K, 3, 512);
        var b = fn.body();
        var plane = Quant.planes(b, Quant.Format.Q6_K, fn.arg("w", st))[15];
        fn.returns(plane);
        String text = com.qxotic.jota.stablehlo.text.MlirPrinter.print(m.build());
        org.junit.jupiter.api.Assertions.assertFalse(
                text.contains("stablehlo.concatenate"), "Q6_K planes concatenate");
        org.junit.jupiter.api.Assertions.assertFalse(
                text.contains("stablehlo.iota"), "Q6_K planes use iota");
    }

    private static byte[] bf16Bytes(Random r, long n) {
        byte[] q = new byte[Math.toIntExact(2 * n)];
        for (int i = 0; i < n; i++) {
            int bits = Float.floatToIntBits(r.nextFloat() - 0.5f) >>> 16;
            q[2 * i] = (byte) bits;
            q[2 * i + 1] = (byte) (bits >> 8);
        }
        return q;
    }
}
