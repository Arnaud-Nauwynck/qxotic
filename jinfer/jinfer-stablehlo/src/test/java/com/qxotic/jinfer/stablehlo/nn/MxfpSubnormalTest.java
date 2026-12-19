package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * qxotic-e3f: MXFP4 blocks with an E8M0 exponent below 2 have a subnormal f32 scale, which XLA CPU
 * flushes to zero. Accepted as a deviation; this pins that it is confined to the subnormal range.
 */
class MxfpSubnormalTest {

    @Test
    void mxfp4SubnormalScalesStayBelowNormalRange() {
        Quant.Format f = Quant.Format.MXFP4;
        byte[] raw = QuantTest.randomBlocks(f, 4, new Random(3));
        // blocks 0 and 1: exponent byte e = 0 and 1 (subnormal scales 2^-128 and 2^-127)
        raw[0] = 0;
        raw[f.blockBytes()] = 1;
        // blocks 2 and 3: exponent 127 and 128 (normal scales), to see the rest decode unchanged
        raw[2 * f.blockBytes()] = 127;
        raw[3 * f.blockBytes()] = (byte) 128;
        TensorType st = Quant.storage(f, 4L * f.elementsPerBlock());

        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        fn.returns(Quant.dequant(fn.body(), f, fn.arg("w", st)));
        Program p = m.build();
        Hlo.assertVerifies(p);
        float[] v =
                Hlo.toFloats(
                        Hlo.run(p, "main", Tensor.of(new DenseElementsAttr(st, raw, false)))
                                .get(0));

        int per = f.elementsPerBlock();
        assertEquals(4 * per, v.length);
        // The codes are twice the E2M1 values, so the largest code magnitude is 12 and the
        // scales are at most 2^-127: every element of the two subnormal-scale blocks is at most
        // 12·2^-127 (about 7.1e-38, a bit under 2·FLT_MIN). XLA flushes the ones below FLT_MIN;
        // this bound is what that deviation can reach.
        float bound = 12f * 0x1p-127f;
        boolean anyNonZero = false;
        for (int i = 0; i < 2 * per; i++) {
            assertTrue(Math.abs(v[i]) <= bound, "subnormal block element " + i + ": " + v[i]);
            anyNonZero |= v[i] != 0f;
        }
        assertTrue(anyNonZero, "the interpreter keeps the subnormal values (not zeroed)");
    }
}
