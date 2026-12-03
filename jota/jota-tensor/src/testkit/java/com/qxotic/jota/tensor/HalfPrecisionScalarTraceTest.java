package com.qxotic.jota.tensor;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.testutil.RunOnAllAvailableBackends;
import com.qxotic.jota.testutil.TensorTestReads;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * {@code Tensor.scalar(v, FP16 / BF16)} inside a trace: the TIR constant must hold the type's own
 * 16 bits (as eager constants and every reader of {@code ScalarConstant} expect), not f32 bits that
 * read back as 0 ({@code x + 1 == x}, {@code sigmoid(x) == exp(x)}).
 */
@RunOnAllAvailableBackends
class HalfPrecisionScalarTraceTest {

    enum Half {
        FP16(DataType.FP16),
        BF16(DataType.BF16);

        final DataType dt;

        Half(DataType dt) {
            this.dt = dt;
        }
    }

    private static Tensor input(DataType dt) {
        return Tensor.of(new float[] {-1f, 0f, 2f}, Shape.of(3)).cast(dt);
    }

    private static void assertValues(float[] expected, Tensor t, DataType dt, float tolerance) {
        for (int i = 0; i < expected.length; i++) {
            float actual = ((Number) TensorTestReads.readValue(t, i, dt)).floatValue();
            assertEquals(expected[i], actual, tolerance, "element " + i);
        }
    }

    @ParameterizedTest
    @EnumSource(Half.class)
    void tracedScalarConstantKeepsItsValue(Half half) {
        DataType dt = half.dt;
        Tensor x = input(dt);
        assertValues(
                new float[] {0f, 1f, 3f},
                Tracer.trace(x, t -> t.add(Tensor.scalar(1, dt))),
                dt,
                0f);
        assertValues(
                new float[] {1.5f, 2.5f, 4.5f},
                Tracer.trace(x, t -> t.add(Tensor.scalar(2.5, dt))),
                dt,
                0f);
        assertValues(
                new float[] {-3f, 0f, 6f},
                Tracer.trace(x, t -> t.multiply(Tensor.scalar(3, dt))),
                dt,
                0f);
    }

    @ParameterizedTest
    @EnumSource(Half.class)
    void tracedSigmoidMatchesEager(Half half) {
        DataType dt = half.dt;
        Tensor x = input(dt);
        Tensor traced = Tracer.trace(x, Tensor::sigmoid);
        float[] expected = new float[3];
        float[] in = {-1f, 0f, 2f};
        for (int i = 0; i < 3; i++) {
            expected[i] = (float) (1 / (1 + Math.exp(-in[i])));
        }
        assertValues(expected, traced, dt, dt == DataType.BF16 ? 1e-2f : 1e-3f);
    }
}
