package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.util.Random;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;
import org.junit.jupiter.api.Test;

/**
 * {@code -Djinfer.exactSigmoid}: the exact vector sigmoid, the default left as it was, and (in a
 * JVM started with the property) the SiLU and SwiGLU kernels at the exact function.
 */
class ExactSigmoidTest {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

    private static float[] inputs(int n) {
        Random r = new Random(7);
        float[] x = new float[n];
        for (int i = 0; i < n; i++) {
            x[i] = (float) (r.nextGaussian() * 6); // past the rational tanh's clamp too
        }
        x[0] = -90f; // e^90 overflows to +inf: sigmoid 0, not NaN
        x[1] = 90f;
        x[2] = 0f;
        return x;
    }

    private static double sigmoid(double x) {
        return 1 / (1 + Math.exp(-x));
    }

    private static float[] lanewise(float[] x, boolean exact) {
        float[] out = new float[x.length];
        for (int i = 0; i + SPECIES.length() <= x.length; i += SPECIES.length()) {
            FloatVector v = FloatVector.fromArray(SPECIES, x, i);
            (exact ? Ops.sigmoidExactVec(v) : Ops.sigmoidVec(v)).intoArray(out, i);
        }
        return out;
    }

    @Test
    void exactFormIsWithinFloatRounding() {
        float[] x = inputs(SPECIES.length() * 64);
        float[] y = lanewise(x, true);
        double worst = 0;
        for (int i = 0; i < x.length; i++) {
            double want = sigmoid(x[i]);
            assertTrue(Float.isFinite(y[i]), "x=" + x[i]);
            worst = Math.max(worst, Math.abs(y[i] - want));
        }
        assertTrue(worst <= 3e-7, "max |error| " + worst);
        assertEquals(0f, y[0]);
        assertEquals(1f, y[1]);
        assertEquals(0.5f, y[2]);
    }

    /** Without the property, {@link Ops#sigmoidVec} is the rational form, ~1e-5 off. */
    @Test
    void defaultStaysRational() {
        assumeTrue(!Ops.EXACT_SIGMOID, "run with -Djinfer.exactSigmoid=true");
        float[] x = inputs(SPECIES.length() * 64);
        float[] y = lanewise(x, false);
        double worst = 0;
        for (int i = 0; i < x.length; i++) {
            float rational = 0.5f + 0.5f * Ops.tanhApprox(0.5f * x[i]);
            assertEquals(rational, y[i], 1e-7f, "x=" + x[i]);
            worst = Math.max(worst, Math.abs(y[i] - sigmoid(x[i])));
        }
        assertTrue(worst > 1e-6, "the rational form should be measurably off: " + worst);
    }

    /** With the property: SiLU and SwiGLU, vector lanes and scalar tail, at the exact function. */
    @Test
    void kernelsUseTheExactForm() {
        assumeTrue(Ops.EXACT_SIGMOID, "only with -Djinfer.exactSigmoid=true");
        int n = SPECIES.length() * 16 + 3; // a scalar tail too
        float[] g = inputs(n);
        float[] u = new float[n];
        for (int i = 0; i < n; i++) {
            u[i] = 1f + i % 5;
        }
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            var silu = Views.fromFloatArray(memory, g);
            Ops.siluInPlace(silu, 0, n);
            var gate = Views.fromFloatArray(memory, g);
            var up = Views.fromFloatArray(memory, u);
            Ops.siluMultiplyInPlace(gate, 0, up, 0, n);
            float[] s = Views.toFloatArray(silu, "silu");
            float[] m = Views.toFloatArray(gate, "gate");
            for (int i = 0; i < n; i++) {
                double want = g[i] * sigmoid(g[i]);
                double tol = 3e-7 * Math.max(1, Math.abs(want));
                assertEquals(want, s[i], tol * 2, "silu x=" + g[i]);
                assertEquals(want * u[i], m[i], tol * 2 * u[i], "swiglu x=" + g[i]);
            }
        }
    }
}
