package com.qxotic.jinfer.stablehlo.nn;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.f32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.i32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.random;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.toFloats;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Qwen4's blocks ({@link HyperConnections}, {@link Ple}) against a plain-Java reference written
 * from {@code Qwen4Exp.mix / combine / groupedNorm / pleEmbeddings / ple} (private there), on the
 * interpreter, on random inputs and padded batches.
 *
 * <p>Each test also keeps a mutation check: the reference with one plausible wiring mistake (the
 * second {@code 1/hc} dropped, stream {@code k} combined with inject {@code k+1}, the n-gram window
 * advanced by {@code count − 1}, the conv taps read in the wrong layout) must be far from the
 * program, so the comparison is sharp enough to catch that mistake.
 */
class Qwen4BlocksTest {

    private static final int T = 5, HC = 4, DIM = 8, LOW = 6, WIDE = HC * DIM;
    private static final float EPS = 1e-6f;
    private static final HyperConnections.Spec SPEC = new HyperConnections.Spec(HC, DIM, LOW, EPS);

    private static final int NGRAM = 3, PER_GRAM = 2, HEADS = 4, HEAD_DIM = 2, KERNEL = 3;
    private static final int KEEP = NGRAM - 1, HIST = (KERNEL - 1) * NGRAM, EOS = 59;
    private static final long[] MULT = {
        0x9E3779B97F4A7C15L, 0xC2B2AE3D27D4EB4FL, 0x165667B19E3779F9L
    };
    private static final int[] OFFSETS = {0, 11, 24, 41}, VOCABS = {11, 13, 17, 19};
    private static final Ple.Spec PLE =
            new Ple.Spec(NGRAM, PER_GRAM, MULT, OFFSETS, VOCABS, EOS, HEAD_DIM, KERNEL, SPEC);

    private static TensorType f32t(long... dims) {
        return TensorType.of(FloatType.F32, dims);
    }

    private static TensorType i32t(long... dims) {
        return TensorType.of(IntegerType.I32, dims);
    }

    private static WeightValues weights(HloBuilder b, Map<String, Value> stored) {
        return new WeightValues(b, stored, name -> Quant.Format.F32);
    }

    // ------------------------------------------------------------ hyper-connections

    @Test
    void mixAndCombineMatchTheJavaReference() {
        Random r = new Random(5);
        float[] res = random(r, T * WIDE, 1.5f);
        float[] branch = random(r, T * DIM, 1f);
        float[] norm = new float[WIDE];
        for (int i = 0; i < WIDE; i++) {
            norm[i] = 1 + 0.2f * (float) r.nextGaussian();
        }
        float[] downInject = random(r, (LOW + HC) * WIDE, (float) (1 / Math.sqrt(WIDE)));
        float[] up = random(r, WIDE * LOW, (float) (1 / Math.sqrt(LOW)));

        HloModule m = new HloModule();
        HloFunction merged = m.function("merged");
        {
            HloBuilder b = merged.body();
            Value rv = merged.arg("r", f32t(T, WIDE));
            Value bv = merged.arg("branch", f32t(T, DIM));
            Map<String, Value> w = new LinkedHashMap<>();
            w.put("t_norm.weight", merged.arg("norm", f32t(WIDE)));
            w.put("t_down_inject.weight", merged.arg("di", f32t(LOW + HC, WIDE)));
            w.put("t_up.weight", merged.arg("up", f32t(WIDE, LOW)));
            HyperConnections.Mix mix =
                    HyperConnections.mix(
                            b, weights(b, w), "t", HyperConnections.Layout.MERGED, rv, SPEC);
            merged.returns(
                    mix.mixed(),
                    mix.inject(),
                    HyperConnections.combine(b, rv, bv, mix.inject(), SPEC));
        }
        HloFunction separate = m.function("separate");
        {
            HloBuilder b = separate.body();
            Value rv = separate.arg("r", f32t(T, WIDE));
            Map<String, Value> w = new LinkedHashMap<>();
            w.put("t_norm.weight", separate.arg("norm", f32t(WIDE)));
            w.put("t_down.weight", separate.arg("down", f32t(LOW, WIDE)));
            w.put("t_inject.weight", separate.arg("inject", f32t(HC, WIDE)));
            w.put("t_up.weight", separate.arg("up", f32t(WIDE, LOW)));
            HyperConnections.Mix mix =
                    HyperConnections.mix(
                            b, weights(b, w), "t", HyperConnections.Layout.SEPARATE, rv, SPEC);
            separate.returns(mix.mixed(), mix.inject());
        }
        Program p = checked(m);
        List<Object> out =
                Hlo.run(
                        p,
                        "merged",
                        f32(res, T, WIDE),
                        f32(branch, T, DIM),
                        f32(norm, WIDE),
                        f32(downInject, LOW + HC, WIDE),
                        f32(up, WIDE, LOW));
        float[] mixed = toFloats(out.get(0)), inject = toFloats(out.get(1));
        float[] combined = toFloats(out.get(2));

        MixRef want = mix(res, norm, downInject, up, true);
        assertClose(want.mixed, mixed, 1e-5, 1e-4);
        assertClose(want.inject, inject, 1e-5, 1e-4);
        assertClose(combine(res, branch, want.inject, 0), combined, 1e-5, 1e-4);

        // the separate layout reads the same rows from two tensors
        List<Object> sep =
                Hlo.run(
                        p,
                        "separate",
                        f32(res, T, WIDE),
                        f32(norm, WIDE),
                        f32(Arrays.copyOfRange(downInject, 0, LOW * WIDE), LOW, WIDE),
                        f32(
                                Arrays.copyOfRange(downInject, LOW * WIDE, (LOW + HC) * WIDE),
                                HC,
                                WIDE),
                        f32(up, WIDE, LOW));
        assertClose(mixed, toFloats(sep.get(0)), 1e-6, 1e-5);
        assertClose(inject, toFloats(sep.get(1)), 1e-6, 1e-5);

        // mutation checks: each mistake moves the result far past the tolerance
        assertFar(mix(res, norm, downInject, up, false).mixed, mixed, "second 1/hc dropped");
        assertFar(combine(res, branch, want.inject, 1), combined, "inject of the next stream");
    }

    private record MixRef(float[] mixed, float[] inject) {}

    private static float[] groupedNorm(float[] x, int rows, float[] gamma) {
        float[] out = new float[rows * WIDE];
        for (int s = 0; s < rows * HC; s++) {
            int base = s * DIM, k = s % HC;
            float ss = 0;
            for (int j = 0; j < DIM; j++) {
                ss += x[base + j] * x[base + j];
            }
            float inv = (float) (1 / Math.sqrt(ss / DIM + EPS));
            for (int j = 0; j < DIM; j++) {
                out[base + j] = x[base + j] * inv * gamma[k * DIM + j];
            }
        }
        return out;
    }

    /** {@code x [rows, in] · wᵀ} for {@code w [out, in]}. */
    private static float[] linear(float[] x, int rows, int in, float[] w, int outDim) {
        float[] y = new float[rows * outDim];
        for (int r = 0; r < rows; r++) {
            for (int o = 0; o < outDim; o++) {
                double acc = 0;
                for (int i = 0; i < in; i++) {
                    acc += x[r * in + i] * w[o * in + i];
                }
                y[r * outDim + o] = (float) acc;
            }
        }
        return y;
    }

    private static float sigmoid(float x) {
        return (float) (1 / (1 + Math.exp(-x)));
    }

    private static float silu(float x) {
        return x * sigmoid(x);
    }

    /** {@code Qwen4Exp.mix} on {@code T} rows; {@code secondScale}: the final {@code 1/hc}. */
    private static MixRef mix(
            float[] res, float[] norm, float[] downInject, float[] up, boolean secondScale) {
        float scale = 1f / HC;
        float[] n = groupedNorm(res, T, norm);
        float[] l = linear(n, T, WIDE, downInject, LOW + HC);
        for (int i = 0; i < l.length; i++) {
            l[i] *= scale;
        }
        float[] inject = new float[T * HC];
        float[] low = new float[T * LOW];
        for (int r = 0; r < T; r++) {
            for (int k = 0; k < HC; k++) {
                inject[r * HC + k] = l[r * (LOW + HC) + LOW + k];
            }
            for (int j = 0; j < LOW; j++) {
                low[r * LOW + j] = silu(l[r * (LOW + HC) + j]);
            }
        }
        float[] gate = linear(low, T, LOW, up, WIDE);
        float[] mixed = new float[T * DIM];
        for (int r = 0; r < T; r++) {
            for (int j = 0; j < DIM; j++) {
                float sum = 0;
                for (int k = 0; k < HC; k++) {
                    int at = r * WIDE + k * DIM + j;
                    sum += n[at] * sigmoid(gate[at]);
                }
                mixed[r * DIM + j] = secondScale ? sum * scale : sum;
            }
        }
        return new MixRef(mixed, inject);
    }

    /** {@code Qwen4Exp.combine}; stream {@code k} reads inject {@code (k + shift) mod hc}. */
    private static float[] combine(float[] res, float[] branch, float[] inject, int shift) {
        float[] out = res.clone();
        for (int r = 0; r < T; r++) {
            for (int k = 0; k < HC; k++) {
                float w = 2 * sigmoid(inject[r * HC + (k + shift) % HC]);
                for (int j = 0; j < DIM; j++) {
                    out[r * WIDE + k * DIM + j] += w * branch[r * DIM + j];
                }
            }
        }
        return out;
    }

    // ------------------------------------------------------------ PLE

    /**
     * Three batches through {@link Ple#rows}, the window carried by the program: a full batch from
     * a zero slot at position 0 (none before it), a padded one (3 of 5 rows) whose window ends in
     * EOS, then one more. Rows of the real rows and the windows equal the reference exactly.
     */
    @Test
    void pleRowsMatchTheJavaReferenceAcrossBatches() {
        HloModule m = new HloModule();
        HloFunction f = m.function("rows");
        {
            HloBuilder b = f.body();
            Value[] out =
                    Ple.rows(
                            b,
                            PLE,
                            f.arg("tokens", i32t(T)),
                            f.arg("window", i32t(KEEP)),
                            f.arg("pos", i32t()),
                            f.arg("count", i32t()));
            f.returns(out[0], out[1]);
        }
        Program p = checked(m);
        int[][] calls = {{3, 59, 4, 1, 59}, {9, 2, 6, 31, 31}, {5, 7, 1, 2, 8}};
        int[] counts = {5, 3, 4};
        int[] window = new int[KEEP]; // the program's zero slot
        int[] history = {-1, -1}; // the Java model's
        int[] mutant = {-1, -1}; // the window advanced by count − 1
        boolean mutantCaught = false;
        int pos = 0;
        for (int c = 0; c < calls.length; c++) {
            int n = counts[c];
            List<Object> out =
                    Hlo.run(p, "rows", i32(calls[c], T), i32(window, KEEP), i32(pos), i32(n));
            int[] rows = ints(out.get(0));
            int[] want = pleRows(calls[c], n, history);
            int[] wrong = pleRows(calls[c], n, mutant);
            assertArrayEquals(want, Arrays.copyOf(rows, n * HEADS), "rows of call " + c);
            mutantCaught |= !Arrays.equals(wrong, Arrays.copyOf(rows, n * HEADS));
            advance(history, calls[c], n);
            advance(mutant, calls[c], n - 1);
            window = ints(out.get(1));
            assertArrayEquals(history, window, "window after call " + c);
            pos += n;
        }
        assertTrue(mutantCaught, "a window advanced by count − 1 must change some row");
    }

    /** {@code Qwen4Exp.pleEmbeddings}' hash rows of the first {@code n} tokens. */
    private static int[] pleRows(int[] tokens, int n, int[] history) {
        int[] rows = new int[n * HEADS];
        long[] ctx = new long[NGRAM];
        for (int i = 0; i < n; i++) {
            ctx[0] = tokens[i];
            boolean cut = false;
            for (int back = 1; back < NGRAM; back++) {
                int t = cut ? -1 : i - back >= 0 ? tokens[i - back] : history[KEEP - back + i];
                cut = cut || t < 0 || t == EOS;
                ctx[back] = cut ? EOS : t;
            }
            for (int g = 2; g <= NGRAM; g++) {
                long mixed = ctx[0] * MULT[0];
                for (int j = 1; j < g; j++) {
                    mixed ^= ctx[j] * MULT[j];
                }
                for (int h0 = 0; h0 < PER_GRAM; h0++) {
                    int h = (g - 2) * PER_GRAM + h0;
                    rows[i * HEADS + h] =
                            (int) (Long.remainderUnsigned(mixed, VOCABS[h]) + OFFSETS[h]);
                }
            }
        }
        return rows;
    }

    /** {@code Qwen4Exp.decode}'s window update after {@code n} rows. */
    private static void advance(int[] history, int[] tokens, int n) {
        for (int i = 0; i < KEEP; i++) {
            int back = KEEP - i;
            history[i] = back <= n ? tokens[n - back] : history[i + n];
        }
    }

    /**
     * {@link Ple#inject} on a padded batch (3 of 5 rows) from a non-zero history: the residual's
     * real rows and the new history against {@code Qwen4Exp.ple}.
     */
    @Test
    void pleInjectMatchesTheJavaReference() {
        Random r = new Random(9);
        int count = 3;
        float[] res = random(r, T * WIDE, 1.5f);
        float[] e = random(r, T * DIM, 1f);
        float[] history = random(r, HIST * WIDE, 0.7f);
        float[] key = random(r, WIDE * DIM, (float) (1 / Math.sqrt(DIM)));
        float[] value = random(r, DIM * DIM, (float) (1 / Math.sqrt(DIM)));
        float[][] norms = new float[3][WIDE];
        for (float[] n : norms) {
            for (int i = 0; i < WIDE; i++) {
                n[i] = 1 + 0.2f * (float) r.nextGaussian();
            }
        }
        float[] taps = random(r, WIDE * KERNEL, 0.5f); // [wide, K], channel-major as the file

        HloModule m = new HloModule();
        HloFunction f = m.function("inject");
        {
            HloBuilder b = f.body();
            Value rv = f.arg("r", f32t(T, WIDE));
            Value ev = f.arg("e", f32t(T, DIM));
            Value hv = f.arg("history", f32t(HIST, WIDE));
            Value cv = f.arg("count", i32t());
            Map<String, Value> w = new LinkedHashMap<>();
            w.put("p.ple_key.weight", f.arg("key", f32t(WIDE, DIM)));
            w.put("p.ple_value.weight", f.arg("value", f32t(DIM, DIM)));
            w.put("p.ple_norm_key.weight", f.arg("nk", f32t(WIDE)));
            w.put("p.ple_norm_query.weight", f.arg("nq", f32t(WIDE)));
            w.put("p.ple_norm_conv.weight", f.arg("nc", f32t(WIDE)));
            w.put("p.ple_conv1d.weight", f.arg("taps", f32t(WIDE, KERNEL)));
            Value[] out = Ple.inject(b, weights(b, w), "p.", PLE, rv, ev, hv, cv);
            f.returns(out[0], out[1]);
        }
        List<Object> out =
                Hlo.run(
                        checked(m),
                        "inject",
                        f32(res, T, WIDE),
                        f32(e, T, DIM),
                        f32(history, HIST, WIDE),
                        i32(count),
                        f32(key, WIDE, DIM),
                        f32(value, DIM, DIM),
                        f32(norms[0], WIDE),
                        f32(norms[1], WIDE),
                        f32(norms[2], WIDE),
                        f32(taps, WIDE, KERNEL));
        float[] next = Arrays.copyOf(toFloats(out.get(0)), count * WIDE);
        float[] nextHistory = toFloats(out.get(1));

        float[][] want = ple(res, e, history, key, value, norms, taps, count, false);
        assertClose(want[0], next, 1e-4, 1e-4);
        assertClose(want[1], nextHistory, 1e-5, 1e-4);
        assertFar(
                ple(res, e, history, key, value, norms, taps, count, true)[0],
                next,
                "conv taps read as [K, wide]");
    }

    /**
     * {@code Qwen4Exp.ple} on the first {@code count} rows: {@code {R', history'}}; {@code
     * tapsTransposed}: the mutation reading the taps as {@code [K, wide]}.
     */
    private static float[][] ple(
            float[] res,
            float[] e,
            float[] history,
            float[] key,
            float[] value,
            float[][] norms,
            float[] taps,
            int count,
            boolean tapsTransposed) {
        float[] k = groupedNorm(linear(e, count, DIM, key, WIDE), count, norms[0]);
        float[] v = linear(e, count, DIM, value, DIM);
        float[] q = groupedNorm(Arrays.copyOf(res, count * WIDE), count, norms[1]);
        float inv = 1f / (float) Math.sqrt(DIM);
        float[] gated = new float[count * WIDE];
        for (int s = 0; s < count * HC; s++) {
            float dot = 0;
            for (int j = 0; j < DIM; j++) {
                dot += k[s * DIM + j] * q[s * DIM + j];
            }
            dot *= inv;
            float g = sigmoid(Math.signum(dot) * (float) Math.sqrt(Math.max(Math.abs(dot), 1e-6f)));
            for (int j = 0; j < DIM; j++) {
                gated[s * DIM + j] = v[(s / HC) * DIM + j] * g;
            }
        }
        float[] padded = new float[(HIST + count) * WIDE];
        System.arraycopy(history, 0, padded, 0, HIST * WIDE);
        System.arraycopy(groupedNorm(gated, count, norms[2]), 0, padded, HIST * WIDE, count * WIDE);
        float[] next = new float[count * WIDE];
        for (int row = 0; row < count; row++) {
            for (int c = 0; c < WIDE; c++) {
                float acc = 0;
                for (int tap = 0; tap < KERNEL; tap++) {
                    float w = tapsTransposed ? taps[tap * WIDE + c] : taps[c * KERNEL + tap];
                    acc += padded[(row + tap * NGRAM) * WIDE + c] * w;
                }
                int at = row * WIDE + c;
                next[at] = res[at] + gated[at] + silu(acc);
            }
        }
        float[] nextHistory = Arrays.copyOfRange(padded, count * WIDE, (count + HIST) * WIDE);
        return new float[][] {next, nextHistory};
    }

    // ------------------------------------------------------------ helpers

    private static Program checked(HloModule m) {
        Program p = m.build();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
        return p;
    }

    private static int[] ints(Object tensor) {
        float[] f = toFloats(tensor);
        int[] out = new int[f.length];
        for (int i = 0; i < f.length; i++) {
            out[i] = (int) f[i];
        }
        return out;
    }

    /** A mutated reference must miss the program by far more than any tolerance used here. */
    private static void assertFar(float[] mutant, float[] actual, String what) {
        double err = Hlo.maxAbsErr(mutant, actual);
        assertTrue(err > 1e-2, what + ": the mutation is only " + err + " away");
    }
}
