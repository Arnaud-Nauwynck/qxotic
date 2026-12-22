package com.qxotic.jinfer.models.qwen4exp;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.f32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.i32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.toFloats;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Qsa;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * {@link Qsa#select} against {@link Qwen4ExpTopK} (libstdc++'s {@code __partial_sort} replayed) on
 * the interpreter: rows with different visible pool counts, scores with many exact zeros (the pools
 * every indexer head scores below zero) and repeated positive values, even and odd budgets, the
 * real budget 512. The kept sets must be equal. A stable top-k keeps other tied pools on these
 * inputs, which the test also requires, so it would catch a program that skipped the replay.
 */
class Qwen4ExpHeapSelectTest {

    private record Case(int rows, int pools, int budget, double zeros, long seed) {}

    @Test
    void keepsTheSamePoolsAsTheJavaHeap() {
        List<Case> cases =
                List.of(
                        new Case(3, 13, 4, 0.5, 1),
                        new Case(4, 40, 8, 0.4, 2),
                        new Case(3, 21, 5, 0.6, 3),
                        new Case(2, 12, 2, 0.7, 4),
                        new Case(5, 33, 7, 0.3, 5),
                        new Case(3, 11, 1, 0.5, 9),
                        new Case(4, 17, 3, 0.5, 10),
                        new Case(3, 300, 64, 0.5, 11),
                        new Case(1, 560, 512, 0.25, 6),
                        new Case(2, 530, 512, 0.1, 7));
        int differsFromStable = 0;
        for (Case c : cases) {
            differsFromStable += check(c, true);
        }
        assertTrue(differsFromStable > 0, "no case where a stable top-k keeps other pools");
        // no tie at the cut in any row: the stable top-k path, the same sets
        check(new Case(3, 20, 6, 0, 8), false);
    }

    /**
     * With {@link Qsa#TIE_REPLAY} unset, the select is the stable top-k: no {@code stablehlo.while}
     * in the program, and the kept sets are the stable top-k sets, ties included.
     */
    @Test
    void stableSelectHasNoLoopAndKeepsTheStableTopK() {
        int t = 3, p = 13, k = 4;
        Random r = new Random(1);
        float[] score = new float[t * p];
        int[] visible = {p - 2, p - 1, p};
        int[] rank = {100, 101, 102};
        for (int i = 0; i < t; i++) {
            for (int j = 0; j < p; j++) {
                score[i * p + j] =
                        j >= visible[i]
                                ? Float.NEGATIVE_INFINITY
                                : r.nextInt(3) == 0 ? 0f : 0.25f * (1 + r.nextInt(3));
            }
        }
        HloModule m = new HloModule();
        HloFunction f = m.function("select");
        f.returns(
                java.lang.ScopedValue.where(Qsa.TIE_REPLAY, false)
                        .call(
                                () ->
                                        Qsa.select(
                                                f.body(),
                                                f.arg("score", TensorType.of(FloatType.F32, t, p)),
                                                f.arg("visible", TensorType.of(IntegerType.I32, t)),
                                                f.arg("rank", TensorType.of(IntegerType.I32, t)),
                                                k,
                                                50)));
        Program program = m.build();
        Hlo.assertRoundTrips(program);
        String text = com.qxotic.jota.stablehlo.text.MlirPrinter.print(program);
        assertFalse(text.contains("stablehlo.while"), "stable select has a loop");
        float[] out =
                toFloats(
                        Hlo.run(program, "select", f32(score, t, p), i32(visible, t), i32(rank, t))
                                .get(0));
        for (int i = 0; i < t; i++) {
            float[] row = Arrays.copyOfRange(score, i * p, (i + 1) * p);
            int[] want = stableTopK(row, visible[i], k);
            int[] got = new int[k];
            for (int j = 0; j < k; j++) {
                got[j] = (int) out[i * k + j];
            }
            Arrays.sort(got);
            assertArrayEquals(want, got, "row " + i);
        }
    }

    /** Returns how many rows a stable top-k would get wrong. */
    private static int check(Case c, boolean ties) {
        Random r = new Random(c.seed());
        int t = c.rows(), p = c.pools(), k = c.budget();
        float[] score = new float[t * p];
        int[] visible = new int[t], rank = new int[t];
        for (int i = 0; i < t; i++) {
            visible[i] = p - (t - 1 - i); // rows later in the batch see more pools
            rank[i] = 100 + i;
            for (int j = 0; j < p; j++) {
                float v;
                if (j >= visible[i]) {
                    v = Float.NEGATIVE_INFINITY;
                } else if (r.nextDouble() < c.zeros()) {
                    v = 0f;
                } else {
                    v = ties ? 0.25f * (1 + r.nextInt(6)) : (float) (1e-3 + r.nextDouble());
                }
                score[i * p + j] = v;
            }
        }
        HloModule m = new HloModule();
        HloFunction f = m.function("select");
        f.returns(
                Qsa.select(
                        f.body(),
                        f.arg("score", TensorType.of(FloatType.F32, t, p)),
                        f.arg("visible", TensorType.of(IntegerType.I32, t)),
                        f.arg("rank", TensorType.of(IntegerType.I32, t)),
                        k,
                        50));
        Program program = m.build();
        Hlo.assertRoundTrips(program);
        float[] out =
                toFloats(
                        Hlo.run(program, "select", f32(score, t, p), i32(visible, t), i32(rank, t))
                                .get(0));
        int wrongStable = 0;
        for (int i = 0; i < t; i++) {
            float[] row = Arrays.copyOfRange(score, i * p, (i + 1) * p);
            int[] heap = new int[k];
            Qwen4ExpTopK.select(row, visible[i], k, heap);
            int[] want = heap.clone();
            Arrays.sort(want);
            int[] got = new int[k];
            for (int j = 0; j < k; j++) {
                got[j] = (int) out[i * k + j];
            }
            Arrays.sort(got);
            assertArrayEquals(want, got, "row " + i + " of " + c);
            int[] stable = stableTopK(row, visible[i], k);
            wrongStable += Arrays.equals(stable, want) ? 0 : 1;
        }
        System.out.printf(
                "qsa select %s: %d of %d rows where a stable top-k keeps other pools%n",
                c, wrongStable, t);
        return wrongStable;
    }

    private static int[] stableTopK(float[] row, int n, int k) {
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Float.compare(row[b], row[a])); // stable: index order on ties
        int[] out = new int[k];
        for (int i = 0; i < k; i++) {
            out[i] = order[i];
        }
        Arrays.sort(out);
        return out;
    }
}
