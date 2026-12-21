package com.qxotic.jinfer.stablehlo.program;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Linear;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.QuantTest;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.op.OptimizationBarrierOp;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * {@link WeightValues}' decode order: a matrix weight is decoded behind an {@code
 * optimization_barrier} with the frontier (the input of its own projection, or of the last one
 * before a {@code get}), vectors and weights used before any projection are not; the values are
 * those of a plain decode.
 */
class WeightValuesTest {

    private static final int D = 64;

    /** Rows of x: more than {@link WeightValues#TILED_MAX_ROWS}, so no projection is tiled. */
    private static final int T = (int) WeightValues.TILED_MAX_ROWS + 1;

    /** {@code w0} (read before any projection), {@code w1}, {@code w2}: Q8_0 [D, D]; n: f32 [D]. */
    private record Built(Program program, Value x, Value y, Map<String, Value> args) {}

    private static Built build(boolean sequenced) {
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        HloBuilder b = fn.body();
        TensorType q = Quant.storage(Quant.Format.Q8_0, D, D);
        Map<String, Value> args = new LinkedHashMap<>();
        Value x = fn.arg("x", TensorType.of(FloatType.F32, T, D));
        for (String w : List.of("w0", "w1", "w2")) {
            args.put(w, fn.arg(w, q));
        }
        args.put("n", fn.arg("n", TensorType.of(FloatType.F32, D)));
        Map<String, Quant.Format> formats =
                Map.of(
                        "w0", Quant.Format.Q8_0,
                        "w1", Quant.Format.Q8_0,
                        "w2", Quant.Format.Q8_0,
                        "n", Quant.Format.F32);
        Value y, out;
        if (sequenced) {
            WeightValues wv = new WeightValues(b, args, formats::get);
            Value h = Linear.apply(b, x, wv.get("w0"));
            y = wv.linear("w1", h);
            Value w2 = wv.get("w2"); // after w1's projection: frontier h
            Value z = Linear.apply(b, y, w2);
            out = b.mul(z, b.broadcastTo(wv.get("n"), T, D));
        } else {
            Map<String, Value> d = new HashMap<>();
            for (var e : args.entrySet()) {
                d.put(e.getKey(), Quant.dequant(b, formats.get(e.getKey()), e.getValue()));
            }
            Value h = Linear.apply(b, x, d.get("w0"));
            y = Linear.apply(b, h, d.get("w1"));
            Value z = Linear.apply(b, y, d.get("w2"));
            out = b.mul(z, b.broadcastTo(d.get("n"), T, D));
        }
        fn.returns(out);
        return new Built(m.build(), x, y, args);
    }

    @Test
    void matrixWeightsAreDecodedAfterTheFrontier() {
        Built p = build(true);
        Hlo.assertVerifies(p.program());
        Hlo.assertRoundTrips(p.program());
        // barrier operand 0 (a weight argument) -> operand 1 (the frontier)
        Map<Value, Value> after = new HashMap<>();
        p.program()
                .operation()
                .walk(
                        (Operation op) -> {
                            if (op.name().equals(OptimizationBarrierOp.NAME)
                                    && op.numOperands() == 2
                                    && op.operand(0).isBlockArgument()) {
                                after.put(op.operand(0), op.operand(1));
                            }
                        });
        assertEquals(2, after.size(), after.toString());
        // w1: its own input h, which is the output of the w0 projection
        Value h = after.get(p.args().get("w1"));
        assertTrue(h != null && !h.isBlockArgument());
        // w2, read with get() after w1's projection: the same frontier
        assertSame(h, after.get(p.args().get("w2")));
        assertTrue(!after.containsKey(p.args().get("w0")), "w0 is read before any projection");
        assertTrue(!after.containsKey(p.args().get("n")), "n is a vector");
    }

    @Test
    void theValuesAreThoseOfAPlainDecode() {
        Random r = new Random(3);
        Tensor x = Hlo.f32(Hlo.random(r, T * D, 1f), T, D);
        TensorType q = Quant.storage(Quant.Format.Q8_0, D, D);
        Object[] inputs = new Object[5];
        inputs[0] = x;
        for (int i = 1; i <= 3; i++) {
            byte[] raw = QuantTest.randomBlocks(Quant.Format.Q8_0, (long) D * D / 32, r, 0.2f);
            inputs[i] = Tensor.of(new DenseElementsAttr(q, raw, false));
        }
        inputs[4] = Hlo.f32(Hlo.random(r, D, 1f), D);
        float[] sequenced = Hlo.toFloats(Hlo.run(build(true).program(), "main", inputs).get(0));
        float[] plain = Hlo.toFloats(Hlo.run(build(false).program(), "main", inputs).get(0));
        assertArrayEquals(plain, sequenced);
    }

    /** A Q4_K projection [32 × 512] of 4 rows, through {@link WeightValues#linear}. */
    private static Program q4kProjection(boolean fused, boolean plain) {
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        HloBuilder b = fn.body();
        Value x = fn.arg("x", TensorType.of(FloatType.F32, 4, 512));
        Value w = fn.arg("w", Quant.storage(Quant.Format.Q4_K, 32, 512));
        Value y;
        if (plain) {
            y = Linear.apply(b, x, Quant.dequant(b, Quant.Format.Q4_K, w));
        } else {
            java.util.function.Supplier<WeightValues> make =
                    () -> new WeightValues(b, Map.of("w", w), n -> Quant.Format.Q4_K);
            WeightValues wv =
                    fused
                            ? ScopedValue.where(WeightValues.FUSED_DECODE, true).call(make::get)
                            : make.get();
            y = wv.linear("w", x);
        }
        fn.returns(y);
        return m.build();
    }

    @Test
    void aFusedQ4kProjectionIsUntiledByPlaneAndGivesThePlainValues() {
        Random r = new Random(5);
        Tensor x = Hlo.f32(Hlo.random(r, 4 * 512, 1f), 4, 512);
        TensorType q = Quant.storage(Quant.Format.Q4_K, 32, 512);
        byte[] raw = QuantTest.randomBlocks(Quant.Format.Q4_K, 32L * 512 / 256, r, 0.2f);
        Tensor w = Tensor.of(new DenseElementsAttr(q, raw, false));
        Program fused = q4kProjection(true, false);
        Hlo.assertVerifies(fused);
        Hlo.assertRoundTrips(fused);
        String text = MlirPrinter.print(fused);
        assertTrue(!text.contains("stablehlo.while"), "untiled");
        assertTrue(!text.contains("stablehlo.iota"), "no iota nibble selection");
        assertTrue(text.contains("batching_dims = [1] x [1]"), text);
        assertTrue(
                MlirPrinter.print(q4kProjection(false, false)).contains("stablehlo.while"),
                "unfused: tiled");
        float[] plain = Hlo.toFloats(Hlo.run(q4kProjection(false, true), "main", x, w).get(0));
        float[] got = Hlo.toFloats(Hlo.run(fused, "main", x, w).get(0));
        assertEquals(plain.length, got.length);
        for (int i = 0; i < plain.length; i++) {
            assertEquals(plain[i], got[i], 1e-4f * (1 + Math.abs(plain[i])), "at " + i);
        }
    }

    /**
     * {@link Moe.Impl#LOOP} under {@code FUSED_DECODE} contracts the expert planes ({@link
     * Quant#planes}, {@link Linear#batchedPlanes}) instead of decoding each expert to f32: the
     * same values as the decoded loop.
     */
    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q4_K", "Q5_K", "Q6_K"})
    void fusedExpertLoopMatchesTheDecodedLoop(Quant.Format f) {
        int tokens = 6, k = 2, experts = 4, dim = 256, fe = 512;
        Random r = new Random(21);
        TensorType gt = Quant.storage(f, new long[] {experts, fe, dim});
        TensorType dt = Quant.storage(f, new long[] {experts, dim, fe});
        Object[] stacks = {
            Tensor.of(
                    new DenseElementsAttr(
                            gt,
                            QuantTest.randomBlocks(
                                    f, (long) experts * fe * dim / f.elementsPerBlock(), r, 0.05f),
                            false)),
            Tensor.of(
                    new DenseElementsAttr(
                            gt,
                            QuantTest.randomBlocks(
                                    f, (long) experts * fe * dim / f.elementsPerBlock(), r, 0.05f),
                            false)),
            Tensor.of(
                    new DenseElementsAttr(
                            dt,
                            QuantTest.randomBlocks(
                                    f, (long) experts * dim * fe / f.elementsPerBlock(), r, 0.05f),
                            false))
        };
        Object x = Hlo.f32(Hlo.random(r, tokens * dim, 1f), tokens, dim);
        Object wts = Hlo.f32(Hlo.random(r, tokens * k, 0.5f), tokens, k);
        float[][] y = new float[2][];
        for (int v = 0; v < 2; v++) {
            HloModule m = new HloModule();
            HloFunction fn = m.function("main");
            HloBuilder b = fn.body();
            Value xv = fn.arg("x", TensorType.of(FloatType.F32, tokens, dim));
            Value wv = fn.arg("wts", TensorType.of(FloatType.F32, tokens, k));
            Map<String, Value> stored = new LinkedHashMap<>();
            stored.put("g", fn.arg("g", gt));
            stored.put("u", fn.arg("u", gt));
            stored.put("d", fn.arg("d", dt));
            // expert ids (t + k') mod E, as i32
            IntegerType i32 = IntegerType.I32;
            Value ids =
                    b.remainder(
                            b.add(b.iota(i32, 0, tokens, k), b.iota(i32, 1, tokens, k)),
                            b.constant(TensorType.of(i32, tokens, k), experts));
            Moe.Routing routing = new Moe.Routing(wv, ids);
            WeightValues w =
                    ScopedValue.where(WeightValues.FUSED_DECODE, v == 1)
                            .call(() -> new WeightValues(b, stored, n -> f));
            fn.returns(
                    Moe.experts(
                            b,
                            Moe.Impl.LOOP,
                            xv,
                            routing,
                            w.experts("g"),
                            w.experts("u"),
                            w.experts("d")));
            Program p = m.build();
            Hlo.assertVerifies(p);
            // the loop's decoded expert (one [F, D] f32 per step) exists only without planes
            String text = com.qxotic.jota.stablehlo.text.MlirPrinter.print(p);
            assertEquals(v == 0, text.contains("1x512x256xf32"), f + " fused=" + (v == 1));
            y[v] =
                    Hlo.toFloats(
                            Hlo.run(
                                            p,
                                            "main",
                                            x,
                                            wts,
                                            stacks[0],
                                            stacks[1],
                                            stacks[2])
                                    .get(0));
        }
        Hlo.assertClose(y[0], y[1], 1e-4, 1e-4);
    }
}
