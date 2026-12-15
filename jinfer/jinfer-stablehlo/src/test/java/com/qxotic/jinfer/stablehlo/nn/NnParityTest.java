package com.qxotic.jinfer.stablehlo.nn;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.f16;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.f32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.i32;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.random;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.toFloats;
import static com.qxotic.jinfer.stablehlo.testing.Hlo.view;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Activations;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Each {@code nn} block against the {@code jinfer-kernels} function it mirrors, on random inputs:
 * the block is exported, verified, round-tripped and interpreted by {@code jota-stablehlo}; the
 * kernel runs on the same values.
 */
class NnParityTest {

    private static TensorType f32t(long... dims) {
        return TensorType.of(FloatType.F32, dims);
    }

    private static Program checked(HloModule m) {
        Program p = m.build();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
        return p;
    }

    @Test
    void rmsNormMatchesNormsRmsnormRows() {
        int rows = 3, dim = 37;
        float eps = 1e-6f;
        Random r = new Random(1);
        float[] x = random(r, rows * dim, 2f);
        float[] w = random(r, dim, 1f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, dim));
        Value wv = f.arg("w", f32t(dim));
        f.returns(Norm.rms(f.body(), xv, wv, eps));
        float[] actual =
                toFloats(Hlo.run(checked(m), "main", f32(x, rows, dim), f32(w, dim)).get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var out = Views.allocateF32(mem, rows * dim);
            Norms.rmsnormRows(out, view(mem, x, rows * dim), view(mem, w, dim), rows, dim, eps);
            assertClose(Views.toFloatArray(out, "out"), actual, 1e-6, 1e-5);
        }
    }

    @Test
    void linearMatchesMatMulGemm() {
        int rows = 3, in = 24, out = 5;
        Random r = new Random(2);
        float[] x = random(r, rows * in, 1f);
        float[] w = random(r, out * in, 0.3f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, in));
        Value wv = f.arg("w", f32t(out, in));
        f.returns(Linear.apply(f.body(), xv, wv));
        float[] actual =
                toFloats(Hlo.run(checked(m), "main", f32(x, rows, in), f32(w, out, in)).get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var c = Views.allocateF32(mem, rows, out);
            MatMul.gemm(view(mem, w, out, in), view(mem, x, rows, in), c, rows);
            assertClose(Views.toFloatArray(c, "c"), actual, 1e-5, 1e-5);
        }
    }

    @Test
    void ropeNeoxPlainMatchesKernel() {
        rope(RoPE.plain(16, 10000.0), 16, 8, true, 5, 3, 2e-5);
    }

    @Test
    void ropeNeoxPartialRotaryMatchesKernel() {
        rope(RoPE.plain(12, 1_000_000.0), 16, 6, true, 41, 4, 2e-5);
    }

    @Test
    void ropeNeoxYarnMatchesKernel() {
        // YaRN blends two float angles; p * angles(1) rounds differently by a few ulps of the angle
        rope(RoPE.yarn(16, 10000.0, 4f, 256, 32f, 1f, 1f, 1f), 16, 8, true, 300, 3, 1e-4);
    }

    @Test
    void ropeInterleavedMatchesKernel() {
        rope(RoPE.plain(16, 500000.0), 16, 8, false, 7, 2, 2e-5);
    }

    @Test
    void nonLinearScheduleIsRejected() {
        RoPE.Schedule quadratic =
                (p, out) -> {
                    for (int j = 0; j < out.length; j++) out[j] = (float) p * p * (j + 1);
                };
        assertThrows(IllegalArgumentException.class, () -> Rope.Tables.of(quadratic, 4));
    }

    private static void rope(
            RoPE.Schedule schedule,
            int hd,
            int lanes,
            boolean neox,
            int start,
            int rows,
            double rtol) {
        int heads = 3;
        Random r = new Random(3);
        float[] x = random(r, rows * heads * hd, 1f);
        int[] positions = new int[rows];
        for (int i = 0; i < rows; i++) positions[i] = start + i;

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, heads, hd));
        Value pv = f.arg("pos", TensorType.of(IntegerType.I32, rows));
        HloBuilder b = f.body();
        Value[] cs = Rope.cosSin(b, pv, Rope.Tables.of(schedule, lanes));
        f.returns(neox ? Rope.neox(b, xv, cs[0], cs[1]) : Rope.interleaved(b, xv, cs[0], cs[1]));
        float[] actual =
                toFloats(
                        Hlo.run(checked(m), "main", f32(x, rows, heads, hd), i32(positions, rows))
                                .get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var q = view(mem, x, x.length);
            var cos = Views.allocateF32(mem, (long) rows * lanes);
            var sin = Views.allocateF32(mem, (long) rows * lanes);
            RoPE.fill(cos, sin, start, rows, lanes, schedule);
            for (int row = 0; row < rows; row++) {
                for (int h = 0; h < heads; h++) {
                    long off = ((long) row * heads + h) * hd;
                    if (neox) RoPE.applyNeox(q, off, row, cos, sin, lanes);
                    else RoPE.applyInterleaved(q, off, row, cos, sin, lanes);
                }
            }
            assertClose(Views.toFloatArray(q, "q"), actual, 2e-6, rtol);
        }
    }

    /**
     * LFM's gated short conv against {@code Convolutions.shortConvScan}: a padded batch (5 rows, 3
     * real) from a non-zero state, 3 taps, 40 channels (vector bands and a scalar tail).
     */
    @Test
    void gatedShortConvMatchesShortConvScan() {
        int rows = 5, count = 3, dim = 40, taps = 3, hist = taps - 1;
        Random r = new Random(11);
        float[] packed = random(r, rows * 3 * dim, 1f);
        float[] kernel = random(r, dim * taps, 0.6f);
        float[] state = random(r, hist * dim, 1f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value pv = f.arg("packed", f32t(rows, 3L * dim));
        Value kv = f.arg("kernel", f32t(dim, taps));
        Value sv = f.arg("state", f32t(hist, dim));
        Value cv = f.arg("count", TensorType.of(IntegerType.I32));
        Value[] y = ShortConv.gated(f.body(), pv, kv, sv, cv);
        f.returns(y[0], y[1]);
        List<Object> out =
                Hlo.run(
                        checked(m),
                        "main",
                        f32(packed, rows, 3L * dim),
                        f32(kernel, dim, taps),
                        f32(state, hist, dim),
                        i32(count));
        float[] actual = toFloats(out.get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var conv = view(mem, state, hist * dim);
            var y0 = Views.allocateF32(mem, count, dim);
            com.qxotic.jinfer.kernels.Convolutions.shortConvScan(
                    view(mem, kernel, dim * taps),
                    conv,
                    view(mem, java.util.Arrays.copyOf(packed, count * 3 * dim), count, 3L * dim),
                    y0,
                    count,
                    dim,
                    taps,
                    3);
            float[] expected = Views.toFloatArray(y0, "y");
            assertClose(expected, java.util.Arrays.copyOf(actual, count * dim), 1e-6, 1e-5);
            assertClose(Views.toFloatArray(conv, "state"), toFloats(out.get(1)), 0, 0);
        }
    }

    /**
     * {@link DeltaNet#causalConvSilu} against {@code Convolutions.causalDepthwiseSilu}: 8 rows from
     * a non-zero state, 4 taps, 32 and 40 channels. The kernel's SiLU is {@code Ops.siluVec}, a
     * rational tanh approximation within ~1.9e-5 of the exact sigmoid (measured 1e-5 here); the
     * block computes the exact SiLU, hence the 3e-5 bound. The convolution itself is exact (the
     * state, its last rows, is compared bit for bit).
     */
    @Test
    void causalConvSiluMatchesKernel() {
        for (int dim : new int[] {32, 40}) {
            int rows = 8, taps = 4, hist = taps - 1;
            Random r = new Random(5 + dim);
            float[] x = random(r, rows * dim, 1f);
            float[] kernel = random(r, dim * taps, 0.5f);
            float[] state = random(r, hist * dim, 1f);
            HloModule m = new HloModule();
            HloFunction f = m.function("main");
            Value[] y =
                    DeltaNet.causalConvSilu(
                            f.body(),
                            f.arg("x", f32t(rows, dim)),
                            f.arg("kernel", f32t(dim, taps)),
                            f.arg("state", f32t(hist, dim)));
            f.returns(y[0], y[1]);
            List<Object> out =
                    Hlo.run(
                            checked(m),
                            "main",
                            f32(x, rows, dim),
                            f32(kernel, dim, taps),
                            f32(state, hist, dim));
            try (Arena arena = Arena.ofShared()) {
                MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
                var st = view(mem, state, hist, dim);
                var o = Views.allocateF32(mem, rows, dim);
                com.qxotic.jinfer.kernels.Convolutions.causalDepthwiseSilu(
                        view(mem, x, rows, dim),
                        view(mem, kernel, dim, taps),
                        st,
                        o,
                        rows,
                        dim,
                        taps);
                System.out.printf(
                        "conv %d: out max err %.2e%n",
                        dim, Hlo.maxAbsErr(Views.toFloatArray(o, "o"), toFloats(out.get(0))));
                assertClose(Views.toFloatArray(o, "o"), toFloats(out.get(0)), 3e-5, 0);
                assertClose(Views.toFloatArray(st, "s"), toFloats(out.get(1)), 0, 0);
            }
        }
    }

    /**
     * Kimi Delta Attention ({@link KimiDelta} gates, L2, scan, post-norm) against {@code
     * KimiDeltaAttention.gates / normalizeQk / scan / postNorm}: 5 rows from a non-zero state, 3
     * heads of 8 (vector path) or of 6 (scalar path), safe and legacy gates.
     */
    /**
     * {@link DeltaNet#postNorm} with each gate: SiLU against {@code GatedDeltaNet.postNorm} (its
     * SiLU is approximate, ~1e-5) (Qwen3.5), sigmoid against {@code Norms.rmsnormRows} + {@code
     * GatedDeltaNet.sigmoidMultiply} (Qwen4); the two gates differ by far more than the tolerance.
     */
    @Test
    void deltaPostNormMatchesKernelsForEachGate() {
        int rows = 3, heads = 2, hd = 8, inner = heads * hd;
        float eps = 1e-6f;
        Random r = new Random(11);
        float[] o = random(r, rows * inner, 1.5f);
        float[] z = random(r, rows * inner, 2f);
        float[] w = random(r, hd, 1f);
        float[][] hlo = new float[2][];
        for (DeltaNet.Gate gate : DeltaNet.Gate.values()) {
            HloModule m = new HloModule();
            HloFunction f = m.function("main");
            Value ov = f.arg("o", f32t(rows, heads, hd));
            Value zv = f.arg("z", f32t(rows, inner));
            Value wv = f.arg("w", f32t(hd));
            f.returns(DeltaNet.postNorm(f.body(), ov, zv, wv, eps, gate));
            hlo[gate.ordinal()] =
                    toFloats(
                            Hlo.run(
                                            checked(m),
                                            "main",
                                            f32(o, rows, heads, hd),
                                            f32(z, rows, inner),
                                            f32(w, hd))
                                    .get(0));
        }
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var silu = Views.allocateF32(mem, rows * inner);
            com.qxotic.jinfer.kernels.GatedDeltaNet.postNorm(
                    view(mem, o, rows * inner),
                    view(mem, z, rows * inner),
                    view(mem, w, hd),
                    silu,
                    rows,
                    heads,
                    hd,
                    eps);
            assertClose(Views.toFloatArray(silu, "silu"), hlo[0], 1e-4, 1e-4);
            var sigmoid = Views.allocateF32(mem, rows * inner);
            Norms.rmsnormRows(
                    sigmoid, view(mem, o, rows * inner), view(mem, w, hd), rows * heads, hd, eps);
            com.qxotic.jinfer.kernels.GatedDeltaNet.sigmoidMultiply(
                    sigmoid, view(mem, z, rows * inner), rows, inner);
            assertClose(Views.toFloatArray(sigmoid, "sigmoid"), hlo[1], 1e-4, 1e-4);
            org.junit.jupiter.api.Assertions.assertTrue(
                    Hlo.maxAbsErr(hlo[0], hlo[1]) > 0.1, "the two gates must differ");
        }
    }

    @Test
    void kimiDeltaMatchesKernels() {
        for (int hd : new int[] {8, 6}) {
            for (boolean safe : new boolean[] {true, false}) {
                kimiDelta(5, 3, hd, safe);
            }
        }
    }

    private static void kimiDelta(int rows, int heads, int hd, boolean safe) {
        int inner = heads * hd;
        float eps = 1e-5f, lb = -5f;
        Random r = new Random(17 + hd);
        float[] q = random(r, rows * inner, 1f), k = random(r, rows * inner, 1f);
        float[] v = random(r, rows * inner, 1f), fp = random(r, rows * inner, 1f);
        float[] bp = random(r, rows * heads, 1f), dt = random(r, inner, 0.5f);
        float[] a = random(r, heads, 1f), state = random(r, heads * hd * hd, 0.3f);
        float[] gate = random(r, rows * inner, 1f), w = random(r, hd, 1f);
        if (!safe) {
            for (int i = 0; i < heads; i++) {
                a[i] = -Math.abs(a[i]);
            }
        }

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value qv = f.arg("q", f32t(rows, inner)), kv = f.arg("k", f32t(rows, inner));
        Value vv = f.arg("v", f32t(rows, inner)), fv = f.arg("f", f32t(rows, inner));
        Value bv = f.arg("beta", f32t(rows, heads)), dv = f.arg("dt", f32t(inner));
        Value av = f.arg("a", f32t(heads)), sv = f.arg("state", f32t(heads, hd, hd));
        Value gv = f.arg("gate", f32t(rows, inner)), wv = f.arg("w", f32t(hd));
        HloBuilder b = f.body();
        Value[] g = KimiDelta.gates(b, fv, bv, dv, av, heads, hd, safe, lb);
        Value[] y =
                KimiDelta.scan(
                        b,
                        KimiDelta.l2(b, qv, heads, hd, eps),
                        KimiDelta.l2(b, kv, heads, hd, eps),
                        vv,
                        g[0],
                        g[1],
                        sv,
                        null);
        f.returns(KimiDelta.postNorm(b, y[0], gv, wv, eps), y[1]);
        List<Object> out =
                Hlo.run(
                        checked(m),
                        "main",
                        f32(q, rows, inner),
                        f32(k, rows, inner),
                        f32(v, rows, inner),
                        f32(fp, rows, inner),
                        f32(bp, rows, heads),
                        f32(dt, inner),
                        f32(a, heads),
                        f32(state, heads, hd, hd),
                        f32(gate, rows, inner),
                        f32(w, hd));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var qm = view(mem, q, rows, inner);
            var km = view(mem, k, rows, inner);
            var gm = Views.allocateF32(mem, rows, inner);
            var betam = Views.allocateF32(mem, rows, heads);
            var st = view(mem, state, heads, hd, hd);
            var o = Views.allocateF32(mem, rows, inner);
            var normed = Views.allocateF32(mem, rows, inner);
            com.qxotic.jinfer.kernels.KimiDeltaAttention.gates(
                    view(mem, fp, rows, inner),
                    view(mem, bp, rows, heads),
                    view(mem, dt, inner),
                    view(mem, a, heads),
                    gm,
                    betam,
                    rows,
                    heads,
                    hd,
                    safe,
                    lb);
            com.qxotic.jinfer.kernels.KimiDeltaAttention.normalizeQk(qm, km, rows, heads, hd, eps);
            com.qxotic.jinfer.kernels.KimiDeltaAttention.scan(
                    qm,
                    km,
                    view(mem, v, rows, inner),
                    gm,
                    betam,
                    st,
                    o,
                    Views.allocateF32(mem, heads, hd),
                    rows,
                    heads,
                    hd);
            com.qxotic.jinfer.kernels.KimiDeltaAttention.postNorm(
                    o,
                    view(mem, gate, rows, inner),
                    view(mem, w, hd),
                    normed,
                    rows,
                    heads,
                    hd,
                    eps);
            String label = "hd " + hd + (safe ? " safe" : " legacy");
            System.out.printf(
                    "kda %s: out max err %.2e, state max err %.2e%n",
                    label,
                    Hlo.maxAbsErr(Views.toFloatArray(normed, "o"), toFloats(out.get(0))),
                    Hlo.maxAbsErr(Views.toFloatArray(st, "s"), toFloats(out.get(1))));
            assertClose(Views.toFloatArray(normed, "o"), toFloats(out.get(0)), 1e-5, 1e-5);
            assertClose(Views.toFloatArray(st, "s"), toFloats(out.get(1)), 1e-5, 1e-5);
        }
    }

    @Test
    void swigluMatchesGemmSiluMultiplyGemm() {
        int rows = 2, dim = 16, hidden = 40;
        Random r = new Random(4);
        float[] x = random(r, rows * dim, 1f);
        float[] wg = random(r, hidden * dim, 0.3f);
        float[] wu = random(r, hidden * dim, 0.3f);
        float[] wd = random(r, dim * hidden, 0.2f);

        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value xv = f.arg("x", f32t(rows, dim));
        Value g = f.arg("gate", f32t(hidden, dim));
        Value u = f.arg("up", f32t(hidden, dim));
        Value d = f.arg("down", f32t(dim, hidden));
        f.returns(Ffn.swiglu(f.body(), xv, g, u, d));
        float[] actual =
                toFloats(
                        Hlo.run(
                                        checked(m),
                                        "main",
                                        f32(x, rows, dim),
                                        f32(wg, hidden, dim),
                                        f32(wu, hidden, dim),
                                        f32(wd, dim, hidden))
                                .get(0));

        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var xs = view(mem, x, rows, dim);
            var h1 = Views.allocateF32(mem, rows, hidden);
            var h2 = Views.allocateF32(mem, rows, hidden);
            var out = Views.allocateF32(mem, rows, dim);
            MatMul.gemm(view(mem, wg, hidden, dim), xs, h1, rows);
            MatMul.gemm(view(mem, wu, hidden, dim), xs, h2, rows);
            Activations.siluMultiplyRows(h1, h2, rows, hidden);
            MatMul.gemm(view(mem, wd, dim, hidden), h1, out, rows);
            assertClose(Views.toFloatArray(out, "out"), actual, 1e-5, 1e-4);
        }
    }

    // ------------------------------------------------------------ attention

    private static final int H = 4, HKV = 2, HD = 8, CTX = 16;

    private static Program attentionProgram(int rows, int window) {
        Attention.Spec spec = Attention.Spec.causal(H, HKV, HD).withWindow(window);
        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        Value q = f.arg("q", f32t(rows, spec.queryDim()));
        Value k = f.arg("k", f32t(rows, spec.kvDim()));
        Value v = f.arg("v", f32t(rows, spec.kvDim()));
        Value kc =
                f.arg(
                        "kcache",
                        TensorType.of(FloatType.F16, CTX, spec.kvDim()),
                        List.of(HloFunction.aliasOutput(1)));
        Value vc =
                f.arg(
                        "vcache",
                        TensorType.of(FloatType.F16, CTX, spec.kvDim()),
                        List.of(HloFunction.aliasOutput(2)));
        Value pos = f.arg("pos", TensorType.of(IntegerType.I32));
        Attention.Result res = Attention.gqa(f.body(), spec, q, k, v, kc, vc, pos);
        f.returns(res.output(), res.keyCache(), res.valueCache());
        return checked(m);
    }

    /** Prefill of 5 rows at 0, then 3 rows at 5, then one decode row at 8, vs the kernel. */
    @Test
    void causalGqaMatchesFlashAttentionCausalPrefill() {
        int qDim = H * HD, kvDim = HKV * HD;
        Random r = new Random(5);
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> kCache = Views.allocateF16(mem, (long) CTX * kvDim);
            MemoryView<MemorySegment> vCache = Views.allocateF16(mem, (long) CTX * kvDim);
            Tensor hk = f16(new float[CTX * kvDim], CTX, kvDim);
            Tensor hv = f16(new float[CTX * kvDim], CTX, kvDim);
            int pos = 0;
            for (int rows : new int[] {5, 3, 1}) {
                float[] q = random(r, rows * qDim, 1f);
                float[] k = random(r, rows * kvDim, 1f);
                float[] v = random(r, rows * kvDim, 1f);

                List<Object> res =
                        Hlo.run(
                                attentionProgram(rows, 0),
                                "main",
                                f32(q, rows, qDim),
                                f32(k, rows, kvDim),
                                f32(v, rows, kvDim),
                                hk,
                                hv,
                                i32(pos));
                hk = (Tensor) res.get(1);
                hv = (Tensor) res.get(2);

                var out = Views.allocateF32(mem, (long) rows * qDim);
                Convert.f32ToF16Rows(
                        view(mem, k, rows * kvDim), kCache, (long) pos * kvDim, rows, kvDim);
                Convert.f32ToF16Rows(
                        view(mem, v, rows * kvDim), vCache, (long) pos * kvDim, rows, kvDim);
                FlashAttention.causalPrefill(
                        view(mem, q, rows * qDim),
                        out,
                        kCache,
                        vCache,
                        H,
                        pos,
                        rows,
                        HD,
                        kvDim,
                        qDim,
                        H / HKV);
                String at = "rows " + rows + " at " + pos;
                assertClose(Views.toFloatArray(out, "out"), toFloats(res.get(0)), 2e-5, 2e-4);
                assertClose(Hlo.f16ToFloats(kCache), toFloats(hk), 0, 0);
                assertClose(Hlo.f16ToFloats(vCache), toFloats(hv), 0, 0);
                pos += rows;
            }
        }
    }

    /**
     * {@code Attention.gqa} with a cell mask (QSA selection) against {@code FlashAttention
     * .flashDecode} over the gathered cells, as {@code Qwen4Exp.selected} attends: 3 rows at
     * position 10 of a filled f16 cache, each with its own random subset of earlier cells plus
     * itself.
     */
    @Test
    void cellMaskedGqaMatchesFlashDecodeOverGatheredCells() {
        int rows = 3, pos = 10, qDim = H * HD, kvDim = HKV * HD;
        Random r = new Random(12);
        float[] q = random(r, rows * qDim, 1f);
        float[] k = random(r, rows * kvDim, 1f);
        float[] v = random(r, rows * kvDim, 1f);
        float[] kc = random(r, CTX * kvDim, 1f);
        float[] vc = random(r, CTX * kvDim, 1f);
        boolean[][] keep = new boolean[rows][CTX];
        float[] mask = new float[rows * CTX];
        for (int i = 0; i < rows; i++) {
            for (int c = 0; c <= pos + i; c++) {
                keep[i][c] = c == pos + i || r.nextBoolean();
                mask[i * CTX + c] = keep[i][c] ? 1 : 0;
            }
        }
        Attention.Spec spec = Attention.Spec.causal(H, HKV, HD);
        HloModule m = new HloModule();
        HloFunction f = m.function("main");
        {
            HloBuilder b = f.body();
            Value qv = f.arg("q", f32t(rows, qDim));
            Value kv = f.arg("k", f32t(rows, kvDim));
            Value vv = f.arg("v", f32t(rows, kvDim));
            Value kcv = f.arg("kc", TensorType.of(FloatType.F16, CTX, kvDim));
            Value vcv = f.arg("vc", TensorType.of(FloatType.F16, CTX, kvDim));
            Value pv = f.arg("pos", TensorType.of(IntegerType.I32));
            Value mv = f.arg("mask", f32t(rows, CTX));
            Value cells = b.compare(HloBuilder.Cmp.NE, mv, b.splatLike(mv, 0));
            Attention.Result res =
                    Attention.gqa(b, spec, qv, kv, vv, kcv, vcv, pv, null, null, null, cells);
            f.returns(res.output());
        }
        float[] actual =
                toFloats(
                        Hlo.run(
                                        checked(m),
                                        "main",
                                        f32(q, rows, qDim),
                                        f32(k, rows, kvDim),
                                        f32(v, rows, kvDim),
                                        f16(kc, CTX, kvDim),
                                        f16(vc, CTX, kvDim),
                                        i32(pos),
                                        f32(mask, rows, CTX))
                                .get(0));
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            // the cache as the batch leaves it: f16, the batch's rows at pos
            float[][] cache = new float[2][];
            float[][] batch = {k, v};
            float[][] before = {kc, vc};
            for (int t = 0; t < 2; t++) {
                var full = Views.allocateF16(mem, (long) CTX * kvDim);
                Convert.f32ToF16Rows(view(mem, before[t], CTX * kvDim), full, 0, CTX, kvDim);
                Convert.f32ToF16Rows(
                        view(mem, batch[t], rows * kvDim), full, (long) pos * kvDim, rows, kvDim);
                cache[t] = Hlo.f16ToFloats(full);
            }
            var scratch = new FlashAttention.DecodeScratch(mem);
            float[] expected = new float[rows * qDim];
            for (int i = 0; i < rows; i++) {
                int cells = 0;
                float[][] picked = {new float[CTX * kvDim], new float[CTX * kvDim]};
                for (int c = 0; c < CTX; c++) {
                    if (keep[i][c]) {
                        for (int t = 0; t < 2; t++) {
                            System.arraycopy(cache[t], c * kvDim, picked[t], cells * kvDim, kvDim);
                        }
                        cells++;
                    }
                }
                var pk = Views.allocateF16(mem, (long) CTX * kvDim);
                var pv = Views.allocateF16(mem, (long) CTX * kvDim);
                Convert.f32ToF16Rows(view(mem, picked[0], CTX * kvDim), pk, 0, CTX, kvDim);
                Convert.f32ToF16Rows(view(mem, picked[1], CTX * kvDim), pv, 0, CTX, kvDim);
                var out = Views.allocateF32(mem, qDim);
                FlashAttention.flashDecode(
                        view(mem, java.util.Arrays.copyOfRange(q, i * qDim, (i + 1) * qDim), qDim),
                        out,
                        pk,
                        pv,
                        null,
                        null,
                        H,
                        cells - 1,
                        0,
                        HD,
                        kvDim,
                        H / HKV,
                        spec.scale(),
                        0,
                        null,
                        scratch);
                System.arraycopy(Views.toFloatArray(out, "out"), 0, expected, i * qDim, qDim);
            }
            assertClose(expected, actual, 2e-5, 2e-4);
        }
    }

    /** Sliding window: against a direct evaluation of the definition on f16-rounded K/V. */
    @Test
    void windowedGqaMatchesDefinition() {
        int rows = 6, pos = 4, window = 3, qDim = H * HD, kvDim = HKV * HD;
        Random r = new Random(6);
        float[] q = random(r, rows * qDim, 1f);
        float[] k = random(r, rows * kvDim, 1f);
        float[] v = random(r, rows * kvDim, 1f);
        float[] kc = random(r, CTX * kvDim, 1f);
        float[] vc = random(r, CTX * kvDim, 1f);
        List<Object> res =
                Hlo.run(
                        attentionProgram(rows, window),
                        "main",
                        f32(q, rows, qDim),
                        f32(k, rows, kvDim),
                        f32(v, rows, kvDim),
                        f16(kc, CTX, kvDim),
                        f16(vc, CTX, kvDim),
                        i32(pos));
        float[] keys = toFloats(res.get(1));
        float[] values = toFloats(res.get(2));
        float[] expected = new float[rows * qDim];
        float scale = (float) (1 / Math.sqrt(HD));
        for (int i = 0; i < rows; i++) {
            int p = pos + i;
            for (int h = 0; h < H; h++) {
                int kvh = h / (H / HKV);
                double max = Double.NEGATIVE_INFINITY;
                double[] s = new double[CTX];
                for (int j = 0; j < CTX; j++) {
                    if (j > p || j <= p - window) {
                        s[j] = Double.NEGATIVE_INFINITY;
                        continue;
                    }
                    double dot = 0;
                    for (int d = 0; d < HD; d++)
                        dot += q[i * qDim + h * HD + d] * keys[j * kvDim + kvh * HD + d];
                    s[j] = dot * scale;
                    max = Math.max(max, s[j]);
                }
                double sum = 0;
                for (int j = 0; j < CTX; j++) sum += s[j] = Math.exp(s[j] - max);
                for (int d = 0; d < HD; d++) {
                    double o = 0;
                    for (int j = 0; j < CTX; j++)
                        o += s[j] / sum * values[j * kvDim + kvh * HD + d];
                    expected[i * qDim + h * HD + d] = (float) o;
                }
            }
        }
        assertClose(expected, toFloats(res.get(0)), 1e-5, 1e-4);
    }

    /**
     * {@code Moe.route} + {@code Moe.experts} (both forms) against {@code Moe.softmaxSelectTopK} +
     * {@code Moe.dispatch} with the SwiGLU expert kernel of {@code Qwen35.moe}, then the shared
     * expert against gemm + siluMultiplyRows + sigmoid-scaled saxpy.
     */
    @Test
    void moeMatchesSoftmaxTopKDispatch() {
        int rows = 5, dim = 16, experts = 8, k = 2, fe = 12, fs = 10;
        Random r = new Random(9);
        float[] x = random(r, rows * dim, 1f);
        float[] router = random(r, experts * dim, 0.5f);
        float[] gate = random(r, experts * fe * dim, 0.25f);
        float[] up = random(r, experts * fe * dim, 0.25f);
        float[] down = random(r, experts * dim * fe, 0.3f);
        float[] sg = random(r, fs * dim, 0.25f);
        float[] su = random(r, fs * dim, 0.25f);
        float[] sd = random(r, dim * fs, 0.3f);
        float[] si = random(r, dim, 0.25f);

        float[] expected = new float[rows * dim];
        try (Arena arena = Arena.ofShared()) {
            MemoryAllocator<MemorySegment> mem = MemoryAllocators.ofArena(arena);
            var logits = Views.allocateF32(mem, rows, experts);
            var xv = view(mem, x, rows, dim);
            MatMul.gemm(view(mem, router, experts, dim), xv, logits, rows);
            int[] topE = new int[rows * k], counts = new int[experts];
            float[] topP = new float[rows * k];
            com.qxotic.jinfer.kernels.Moe.softmaxSelectTopK(
                    logits, rows, experts, k, topE, topP, counts);
            var routing = new com.qxotic.jinfer.kernels.Moe.Routing(topE, topP, counts, k);
            var g = Views.allocateF32(mem, rows, fe);
            var u = Views.allocateF32(mem, rows, fe);
            var out = Views.allocateF32(mem, rows, dim);
            var gw = view(mem, gate, experts, fe, dim);
            var uw = view(mem, up, experts, fe, dim);
            var dw = view(mem, down, experts, dim, fe);
            var gs = Views.sliceLeadingAxis(gw);
            var us = Views.sliceLeadingAxis(uw);
            var ds = Views.sliceLeadingAxis(dw);
            com.qxotic.jinfer.kernels.Moe.dispatch(
                    routing,
                    rows,
                    dim,
                    xv,
                    Views.allocateF32(mem, rows, dim),
                    Views.allocateF32(mem, rows, dim),
                    out,
                    null,
                    (e, n, gather, o) -> {
                        MatMul.gemm(gs[e], gather, g, n);
                        MatMul.gemm(us[e], gather, u, n);
                        Activations.siluMultiplyRows(g, u, n, fe);
                        MatMul.gemm(ds[e], g, o, n);
                    });
            float[] routed = Views.toFloatArray(out, "out");
            var sgv = Views.allocateF32(mem, rows, fs);
            var suv = Views.allocateF32(mem, rows, fs);
            var so = Views.allocateF32(mem, rows, dim);
            var sc = Views.allocateF32(mem, rows, 1);
            MatMul.gemm(view(mem, sg, fs, dim), xv, sgv, rows);
            MatMul.gemm(view(mem, su, fs, dim), xv, suv, rows);
            Activations.siluMultiplyRows(sgv, suv, rows, fs);
            MatMul.gemm(view(mem, sd, dim, fs), sgv, so, rows);
            MatMul.gemm(view(mem, si, 1, dim), xv, sc, rows);
            float[] shared = Views.toFloatArray(so, "so");
            float[] scale = Views.toFloatArray(sc, "sc");
            for (int i = 0; i < rows * dim; i++)
                expected[i] = routed[i] + Activations.sigmoid(scale[i / dim]) * shared[i];
        }

        for (Moe.Impl impl : Moe.Impl.values()) {
            HloModule m = new HloModule();
            HloFunction f = m.function("main");
            Value xv = f.arg("x", f32t(rows, dim));
            Value rv = f.arg("router", f32t(experts, dim));
            Value gv = f.arg("gate", f32t(experts, fe, dim));
            Value uv = f.arg("up", f32t(experts, fe, dim));
            Value dv = f.arg("down", f32t(experts, dim, fe));
            Value sgv = f.arg("sg", f32t(fs, dim));
            Value suv = f.arg("su", f32t(fs, dim));
            Value sdv = f.arg("sd", f32t(dim, fs));
            Value siv = f.arg("si", f32t(dim));
            HloBuilder b = f.body();
            Moe.Routing routing = Moe.route(b, xv, rv, k);
            f.returns(
                    b.add(
                            Moe.experts(b, impl, xv, routing, gv, uv, dv),
                            Moe.sharedExpert(b, xv, sgv, suv, sdv, siv)));
            float[] actual =
                    toFloats(
                            Hlo.run(
                                            checked(m),
                                            "main",
                                            f32(x, rows, dim),
                                            f32(router, experts, dim),
                                            f32(gate, experts, fe, dim),
                                            f32(up, experts, fe, dim),
                                            f32(down, experts, dim, fe),
                                            f32(sg, fs, dim),
                                            f32(su, fs, dim),
                                            f32(sd, dim, fs),
                                            f32(si, dim))
                                    .get(0));
            assertClose(expected, actual, 1e-5, 1e-4);
        }
    }

    /**
     * {@code Moe.Impl.LOOP} against the dense form where every expert gets more routes than {@code
     * Moe.LOOP_TILE}: 12 rows top 3 of 4 experts, 9 routes per expert on average, so an expert
     * spans several tiles and most end in a partial one; one tile a step, and several (the last
     * step reading past the last tile).
     */
    @Test
    void expertLoopSplitsAnExpertIntoTiles() {
        int rows = 12, dim = 16, experts = 4, k = 3, fe = 12;
        Random r = new Random(17);
        float[] x = random(r, rows * dim, 1f);
        float[] router = random(r, experts * dim, 0.5f);
        float[] gate = random(r, experts * fe * dim, 0.25f);
        float[] up = random(r, experts * fe * dim, 0.25f);
        float[] down = random(r, experts * dim * fe, 0.3f);
        int[] groups = {0, 1, 2, 5};
        float[][] out = new float[groups.length][];
        int saved = Moe.LOOP_GROUP;
        for (int i = 0; i < groups.length; i++) {
            Moe.LOOP_GROUP = Math.max(1, groups[i]);
            Moe.Impl impl = groups[i] == 0 ? Moe.Impl.DENSE : Moe.Impl.LOOP;
            HloModule m = new HloModule();
            HloFunction f = m.function("main");
            Value xv = f.arg("x", f32t(rows, dim));
            Value rv = f.arg("router", f32t(experts, dim));
            Value gv = f.arg("gate", f32t(experts, fe, dim));
            Value uv = f.arg("up", f32t(experts, fe, dim));
            Value dv = f.arg("down", f32t(experts, dim, fe));
            HloBuilder b = f.body();
            f.returns(Moe.experts(b, impl, xv, Moe.route(b, xv, rv, k), gv, uv, dv));
            out[i] =
                    toFloats(
                            Hlo.run(
                                            checked(m),
                                            "main",
                                            f32(x, rows, dim),
                                            f32(router, experts, dim),
                                            f32(gate, experts, fe, dim),
                                            f32(up, experts, fe, dim),
                                            f32(down, experts, dim, fe))
                                    .get(0));
        }
        Moe.LOOP_GROUP = saved;
        for (int i = 1; i < groups.length; i++) {
            assertClose(out[0], out[i], 1e-5, 1e-4);
        }
    }
}
