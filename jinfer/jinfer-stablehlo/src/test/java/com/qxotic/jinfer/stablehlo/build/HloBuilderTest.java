package com.qxotic.jinfer.stablehlo.build;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.f32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.i32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.toFloats;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * Every {@link HloBuilder} operation: the program verifies, survives text / generic / portable
 * round trips, and the {@code jota-stablehlo} interpreter computes the expected values.
 */
class HloBuilderTest {

    private static final TensorType F32_2x3 = TensorType.of(FloatType.F32, 2, 3);
    private static final long MUL_A = 0x9E3779B97F4A7C15L, MUL_B = 0xC2B2AE3D27D4EB4FL;
    private static final long VOCAB = 1_000_003L;

    /** One module with one function per feature, so the round trips cover all of them at once. */
    private static Program module() {
        HloModule m = new HloModule("builder_test");

        HloFunction ew = m.function("elementwise");
        {
            HloBuilder b = ew.body();
            Value x = ew.arg("x", F32_2x3);
            Value y = ew.arg("y", F32_2x3);
            Value s = b.add(b.mul(x, y), b.splatLike(x, 1));
            Value r = b.select(b.compare(Cmp.GT, x, y), s, b.neg(s));
            ew.returns(r, b.silu(x), b.rsqrt(b.addScalar(b.mul(x, x), 1)));
        }

        HloFunction red = m.function("reductions");
        {
            HloBuilder b = red.body();
            Value x = red.arg("x", F32_2x3);
            red.returns(b.reduceSum(x, 1), b.reduceMax(x, 0), b.reduceSum(x, 0, 1));
        }

        HloFunction dot = m.function("dot");
        {
            HloBuilder b = dot.body();
            Value x = dot.arg("x", F32_2x3);
            Value w = dot.arg("w", TensorType.of(FloatType.F32, 4, 3));
            dot.returns(
                    b.dotGeneral(x, w, new long[0], new long[0], new long[] {1}, new long[] {1}));
        }

        HloFunction shape = m.function("shapes");
        {
            HloBuilder b = shape.body();
            Value x = shape.arg("x", F32_2x3);
            Value t = b.transpose(x, 1, 0);
            Value r = b.reshape(t, 6);
            Value c = b.concatenate(0, r, b.sliceAxis(r, 0, 1, 3));
            Value bc = b.broadcastInDim(b.sliceAxis(x, 0, 0, 1), new long[] {0, 1}, 2, 3);
            shape.returns(c, bc, b.iota(IntegerType.I32, 1, 2, 3));
        }

        HloFunction idx = m.function("indexing");
        {
            HloBuilder b = idx.body();
            Value table = idx.arg("table", TensorType.of(FloatType.F32, 4, 2));
            Value ids = idx.arg("ids", TensorType.of(IntegerType.I32, 3));
            Value pos = idx.arg("pos", TensorType.of(IntegerType.I32));
            Value zero = b.scalar(IntegerType.I32, 0);
            Value row = b.dynamicSlice(table, List.of(pos, zero), 1, 2);
            Value upd = b.dynamicUpdateSlice(table, b.mulScalar(row, 10), List.of(zero, zero));
            HloBuilder.TopK top = b.topK(b.reshape(table, 8), 3);
            idx.returns(b.take(table, ids), upd, top.values(), top.indices());
        }

        HloFunction ints = m.function("unsigned64");
        {
            // the PLE n-gram hash: wrapping ui64 products, xor, unsigned remainder
            HloBuilder b = ints.body();
            IntegerType u64 = IntegerType.unsigned(64);
            Value t = b.convert(ints.arg("t", TensorType.of(IntegerType.I32, 4)), u64);
            Value m1 = b.constantI64(u64, new long[] {MUL_A, MUL_A, MUL_A, MUL_A}, 4);
            Value m2 = b.constantI64(u64, new long[] {MUL_B, MUL_B, MUL_B, MUL_B}, 4);
            Value mixed = b.xor(b.mul(t, m1), b.mul(b.addScalar(t, 1), m2));
            Value vocab = b.constantI64(u64, new long[] {VOCAB, VOCAB, VOCAB, VOCAB}, 4);
            Value centered =
                    b.sub(b.convert(t, IntegerType.I32), b.constantI32(new int[] {2, 2, 2, 2}, 4));
            ints.returns(
                    mixed,
                    b.convert(b.remainder(mixed, vocab), IntegerType.I32),
                    b.sign(b.convert(centered, FloatType.F32)));
        }

        HloFunction loop = m.function("loop");
        {
            HloBuilder b = loop.body();
            Value n = loop.arg("n", TensorType.of(IntegerType.I32));
            Value i0 = b.scalar(IntegerType.I32, 0);
            Value acc0 = b.scalar(FloatType.F32, 0);
            List<Value> out =
                    b.whileLoop(
                            List.of(i0, acc0, n),
                            c -> c.b().compare(Cmp.LT, c.arg(0), c.arg(2)),
                            c -> {
                                HloBuilder bb = c.b();
                                Value i = c.arg(0);
                                Value acc = bb.add(c.arg(1), bb.convert(i, FloatType.F32));
                                return List.of(bb.addScalar(i, 1), acc, c.arg(2));
                            });
            loop.returns(out.get(1));
        }

        HloFunction helper = m.privateFunction("double_it");
        {
            Value x = helper.arg("x", F32_2x3);
            helper.returns(helper.body().mulScalar(x, 2));
        }
        HloFunction caller = m.function("caller");
        {
            Value x = caller.arg("x", F32_2x3);
            caller.returns(caller.body().call(helper, List.of(x)));
        }
        return m.build();
    }

    @Test
    void verifiesAndRoundTrips() {
        Program p = module();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
    }

    @Test
    void elementwise() {
        float[] x = {1, -2, 3, 0.5f, 0, -1};
        float[] y = {0, 1, 3, -1, 2, -2};
        List<Object> r = Hlo.run(module(), "elementwise", f32(x, 2, 3), f32(y, 2, 3));
        float[] sel = toFloats(r.get(0));
        float[] silu = toFloats(r.get(1));
        float[] rs = toFloats(r.get(2));
        for (int i = 0; i < x.length; i++) {
            float s = x[i] * y[i] + 1;
            assertEquals(x[i] > y[i] ? s : -s, sel[i], 1e-6, "select " + i);
            assertEquals(x[i] / (1 + Math.exp(-x[i])), silu[i], 1e-6, "silu " + i);
            assertEquals(1 / Math.sqrt(x[i] * x[i] + 1), rs[i], 1e-6, "rsqrt " + i);
        }
    }

    @Test
    void reductions() {
        List<Object> r =
                Hlo.run(module(), "reductions", f32(new float[] {1, 2, 3, 4, 5, -6}, 2, 3));
        assertArrayEquals(new float[] {6, 3}, toFloats(r.get(0)));
        assertArrayEquals(new float[] {4, 5, 3}, toFloats(r.get(1)));
        assertArrayEquals(new float[] {9}, toFloats(r.get(2)));
    }

    @Test
    void dotGeneralIsXTimesWTransposed() {
        float[] x = {1, 2, 3, 4, 5, 6};
        float[] w = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1};
        List<Object> r = Hlo.run(module(), "dot", f32(x, 2, 3), f32(w, 4, 3));
        assertArrayEquals(new float[] {1, 2, 3, 6, 4, 5, 6, 15}, toFloats(r.get(0)));
    }

    @Test
    void shapes() {
        List<Object> r = Hlo.run(module(), "shapes", f32(new float[] {1, 2, 3, 4, 5, 6}, 2, 3));
        assertArrayEquals(new float[] {1, 4, 2, 5, 3, 6, 4, 2}, toFloats(r.get(0)));
        assertArrayEquals(new float[] {1, 2, 3, 1, 2, 3}, toFloats(r.get(1)));
        assertArrayEquals(new float[] {0, 1, 2, 0, 1, 2}, toFloats(r.get(2)));
    }

    @Test
    void indexing() {
        float[] table = {0, 1, 10, 11, 20, 21, 30, 31};
        List<Object> r =
                Hlo.run(
                        module(),
                        "indexing",
                        f32(table, 4, 2),
                        i32(new int[] {3, 0, 2}, 3),
                        i32(2));
        assertArrayEquals(new float[] {30, 31, 0, 1, 20, 21}, toFloats(r.get(0)));
        assertArrayEquals(new float[] {200, 210, 10, 11, 20, 21, 30, 31}, toFloats(r.get(1)));
        assertArrayEquals(new float[] {31, 30, 21}, toFloats(r.get(2)));
        assertArrayEquals(new float[] {7, 6, 5}, toFloats(r.get(3)));
    }

    /** Wrap-around products and values at or above 2^63 as Java's unsigned long arithmetic. */
    @Test
    void unsigned64HashMatchesJava() {
        int[] t = {0, 1, 2, 123456789};
        List<Object> r = Hlo.run(module(), "unsigned64", i32(t, 4));
        com.qxotic.jota.stablehlo.attr.DenseElementsAttr mixed =
                ((com.qxotic.jota.stablehlo.interpret.Tensor) r.get(0)).toDense();
        float[] rem = toFloats(r.get(1));
        float[] sign = toFloats(r.get(2));
        boolean high = false;
        for (int i = 0; i < t.length; i++) {
            long want = (t[i] * MUL_A) ^ ((t[i] + 1L) * MUL_B);
            high |= want < 0;
            assertEquals(want, mixed.getLong(i), "mixed " + i);
            assertEquals(Long.remainderUnsigned(want, VOCAB), (long) rem[i], "remainder " + i);
            assertEquals(Math.signum((float) (t[i] - 2)), sign[i], "sign " + i);
        }
        assertEquals(true, high, "a value at or above 2^63 is covered");
    }

    @Test
    void whileLoopSums() {
        List<Object> r = Hlo.run(module(), "loop", i32(5));
        assertArrayEquals(new float[] {10}, toFloats(r.get(0)));
    }

    @Test
    void callsPrivateFunction() {
        Program p = module();
        List<Object> r = Hlo.run(p, "caller", f32(new float[] {1, 2, 3, 4, 5, 6}, 2, 3));
        assertArrayEquals(new float[] {2, 4, 6, 8, 10, 12}, toFloats(r.get(0)));
        assertEquals(true, MlirPrinter.print(p).contains("func.func private @double_it"));
    }

    @Test
    void shapeErrorsFailAtTheCall() {
        HloModule m = new HloModule();
        HloFunction f = m.function("bad");
        Value x = f.arg("x", F32_2x3);
        Value y = f.arg("y", TensorType.of(FloatType.F32, 3, 2));
        HloBuilder b = f.body();
        assertThrows(IllegalArgumentException.class, () -> b.add(x, y));
        assertThrows(
                IllegalArgumentException.class,
                () -> b.dotGeneral(x, x, new long[0], new long[0], new long[] {1}, new long[] {0}));
        assertThrows(IllegalArgumentException.class, () -> b.reshape(x, 5));
        assertThrows(IllegalStateException.class, m::build);
    }

    @Test
    void whileRegionsMustNotCapture() {
        HloModule m = new HloModule();
        HloFunction f = m.function("capture");
        Value n = f.arg("n", TensorType.of(IntegerType.I32));
        HloBuilder b = f.body();
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        b.whileLoop(
                                List.of(b.scalar(IntegerType.I32, 0)),
                                c -> c.b().compare(Cmp.LT, c.arg(0), n),
                                c -> List.of(c.b().addScalar(c.arg(0), 1))));
    }

    @Test
    void aliasedArgumentsArePrinted() {
        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value x = f.arg("cache", F32_2x3, List.of(HloFunction.aliasOutput(0)));
        f.returns(f.body().mulScalar(x, 2));
        Program p = m.build();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
        assertEquals(true, MlirPrinter.print(p).contains("tf.aliasing_output = 0 : i32"));
    }
}
