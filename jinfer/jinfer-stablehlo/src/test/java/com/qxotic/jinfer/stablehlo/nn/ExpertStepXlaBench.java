package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.jota.runtime.xla.XlaPrograms;
import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBuffer;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBufferType;
import com.qxotic.jota.runtime.xla.pjrt.PjrtClient;
import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import com.qxotic.jota.runtime.xla.pjrt.PjrtLoadedExecutable;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_BENCH=1} and a PJRT plugin): the step of {@link Moe.Impl#LOOP} on XLA
 * CPU, one {@code 512 × 2048} expert a step for {@value #STEPS} steps (a Qwen4-35B {@code
 * prefill_32} layer reads about that many experts per projection), each step a product with {@code
 * x [R, 2048]}. Forms ({@code -Dbench.only=dot,alone,fused}): decode then dot (the loop's), the
 * decode reduced to a sum, and decode + products fused in one variadic reduce (slower: XLA CPU
 * re-decodes per row). {@code BENCH_F} sets the expert's rows, {@code BENCH_FORMATS} the formats. A
 * decode-only form behind a barrier is not shown: XLA compiles that loop as one single-threaded
 * "small call", which misleads.
 */
class ExpertStepXlaBench {

    private static final int E = 256, D = 2048, STEPS = 165, RUNS = 10;
    private static final int F = Integer.parseInt(System.getenv().getOrDefault("BENCH_F", "512"));

    /**
     * {@code BENCH_FORMATS} (comma-separated {@link Quant.Format} names), Q4_K and Q6_K by default.
     */
    private static final Quant.Format[] FORMATS =
            java.util.Arrays.stream(
                            System.getenv().getOrDefault("BENCH_FORMATS", "Q4_K,Q6_K").split(","))
                    .map(String::trim)
                    .map(Quant.Format::valueOf)
                    .toArray(Quant.Format[]::new);

    /** The step's {@code [F, R]} from one stored expert {@code [1, ...]} and {@code x [R, D]}. */
    private interface Step {
        Value apply(HloBuilder b, Value expert, Value x);
    }

    @Test
    void steps() {
        assumeTrue(System.getenv("JINFER_HLO_BENCH") != null, "JINFER_HLO_BENCH not set");
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(config);
        Random r = new Random(1);
        String only = System.getProperty("bench.only", "");
        try (PjrtClient client = PjrtClient.create(api);
                Arena arena = Arena.ofConfined()) {
            PjrtDevice device = client.devices().get(0);
            for (Quant.Format f : FORMATS) {
                byte[] raw =
                        QuantTest.randomBlocks(
                                f, (long) E * F * D / f.elementsPerBlock(), r, 0.03f);
                TensorType st = Quant.storage(f, E, F, D);
                PjrtBuffer w =
                        client.bufferFromHost(
                                arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw)),
                                PjrtBufferType.S8,
                                st.dims(),
                                device);
                for (int rows : new int[] {4, 1}) {
                    MemorySegment xs = arena.allocate(4L * rows * D, 64);
                    for (int i = 0; i < rows * D; i++) {
                        xs.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) r.nextGaussian());
                    }
                    PjrtBuffer x =
                            client.bufferFromHost(
                                    xs, PjrtBufferType.F32, new long[] {rows, D}, device);
                    String p = f + " R=" + rows + " ";
                    if (only.isEmpty() || only.contains("dot")) {
                        time(
                                api,
                                client,
                                p + "decode + dot",
                                st,
                                w,
                                x,
                                (b, e, xv) ->
                                        wl(b, Quant.dequant(b, f, b.reshape(e, dims(e))), xv));
                    }
                    if (only.isEmpty() || only.contains("alone")) {
                        time(
                                api,
                                client,
                                p + "decode alone",
                                st,
                                w,
                                x,
                                (b, e, xv) ->
                                        b.broadcastInDim(
                                                b.reduceSum(
                                                        Quant.dequant(b, f, b.reshape(e, dims(e))),
                                                        1),
                                                new long[] {0},
                                                F,
                                                rows));
                    }
                    if (only.contains("split")) {
                        for (int parts : new int[] {2, 4, 8}) {
                            time(
                                    api,
                                    client,
                                    p + "split " + parts + " x (decode + dot)",
                                    st,
                                    w,
                                    x,
                                    (b, e, xv) -> {
                                        Value er = b.reshape(e, dims(e));
                                        long rowsPer = F / parts;
                                        Value[] ys = new Value[parts];
                                        for (int i = 0; i < parts; i++) {
                                            ys[i] =
                                                    wl(
                                                            b,
                                                            Quant.dequant(
                                                                    b,
                                                                    f,
                                                                    b.sliceAxis(
                                                                            er,
                                                                            0,
                                                                            i * rowsPer,
                                                                            (i + 1) * rowsPer)),
                                                            xv);
                                        }
                                        return b.concatenate(0, ys);
                                    });
                        }
                    }
                    if (only.contains("bar")) {
                        time(
                                api,
                                client,
                                p + "decode | barrier | dot",
                                st,
                                w,
                                x,
                                (b, e, xv) ->
                                        wl(
                                                b,
                                                b.optimizationBarrier(
                                                                Quant.dequant(
                                                                        b,
                                                                        f,
                                                                        b.reshape(e, dims(e))))
                                                        .get(0),
                                                xv));
                        time(
                                api,
                                client,
                                p + "decode | barrier | variadic",
                                st,
                                w,
                                x,
                                (b, e, xv) ->
                                        variadic(
                                                b,
                                                b.optimizationBarrier(
                                                                Quant.dequant(
                                                                        b,
                                                                        f,
                                                                        b.reshape(e, dims(e))))
                                                        .get(0),
                                                xv));
                    }
                    if (only.isEmpty() || only.contains("fused")) {
                        time(
                                api,
                                client,
                                p + "fused variadic reduce",
                                st,
                                w,
                                x,
                                (b, e, xv) ->
                                        variadic(
                                                b, Quant.dequant(b, f, b.reshape(e, dims(e))), xv));
                    }
                }
            }
        }
    }

    /** {@code w [F, D] · xᵀ} with the weight on the left, as the loop's dots. */
    private static Value wl(HloBuilder b, Value w, Value x) {
        return b.dotGeneral(w, x, new long[0], new long[0], new long[] {1}, new long[] {1});
    }

    private static long[] dims(Value e) {
        long[] d = HloBuilder.dims(e);
        return java.util.Arrays.copyOfRange(d, 1, d.length);
    }

    /** {@code w [F, D] · xᵀ} as one variadic reduce over {@code D} of {@code R} products. */
    static Value variadic(HloBuilder b, Value w, Value x) {
        long rows = HloBuilder.dims(x)[0];
        int n = (int) rows;
        List<Value> ops = new java.util.ArrayList<>();
        for (int i = 0; i < n; i++) {
            Value xi = b.reshape(b.sliceAxis(x, 0, i, i + 1), D);
            ops.add(b.mul(w, b.broadcastInDim(xi, new long[] {1}, F, D)));
        }
        TensorType s = TensorType.of(FloatType.F32);
        com.qxotic.jota.stablehlo.ir.Block body = new com.qxotic.jota.stablehlo.ir.Block();
        List<Value> l = new java.util.ArrayList<>(), rr = new java.util.ArrayList<>();
        for (int i = 0; i < n; i++) {
            l.add(body.addArgument(s, null));
        }
        for (int i = 0; i < n; i++) {
            rr.add(body.addArgument(s, null));
        }
        HloBuilder bb = new HloBuilder(body);
        List<Value> sums = new java.util.ArrayList<>();
        for (int i = 0; i < n; i++) {
            sums.add(bb.add(l.get(i), rr.get(i)));
        }
        bb.emit("stablehlo.return", sums, List.of(), List.of(), List.of());
        List<Value> operands = new java.util.ArrayList<>(ops);
        for (int i = 0; i < n; i++) {
            operands.add(b.constant(s, 0));
        }
        List<com.qxotic.jota.stablehlo.type.Type> outs = new java.util.ArrayList<>();
        for (int i = 0; i < n; i++) {
            outs.add(TensorType.of(FloatType.F32, F, 1));
        }
        TensorType o = TensorType.of(FloatType.F32, F);
        List<Value> res =
                b.emit(
                                "stablehlo.reduce",
                                operands,
                                java.util.Collections.nCopies(n, o),
                                List.of(
                                        new com.qxotic.jota.stablehlo.attr.NamedAttribute(
                                                "dimensions",
                                                com.qxotic.jota.stablehlo.attr.DenseArrayAttr.i64(
                                                        1))),
                                List.of(com.qxotic.jota.stablehlo.ir.Region.of(body)))
                        .results();
        Value[] cols = res.stream().map(v -> b.reshape(v, F, 1)).toArray(Value[]::new);
        return n == 1 ? cols[0] : b.concatenate(1, cols);
    }

    private static void time(
            PjrtApi api,
            PjrtClient client,
            String label,
            TensorType wType,
            PjrtBuffer w,
            PjrtBuffer x,
            Step step) {
        PjrtDevice device = client.devices().get(0);
        long rows = x.dimensions()[0];
        HloModule m = new HloModule("bench");
        HloFunction fn = m.function("main");
        Value wv = fn.arg("w", wType);
        Value xv = fn.arg("x", TensorType.of(FloatType.F32, rows, D));
        HloBuilder b = fn.body();
        IntegerType i32 = IntegerType.I32;
        List<Value> out =
                b.whileLoop(
                        List.of(
                                b.scalar(i32, 0),
                                b.constant(TensorType.of(FloatType.F32, F, rows), 0),
                                wv,
                                xv),
                        c -> c.b().compare(HloBuilder.Cmp.LT, c.arg(0), c.b().scalar(i32, STEPS)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value e =
                                    bb.remainder(
                                            bb.mul(c.arg(0), bb.scalar(i32, 7)),
                                            bb.scalar(i32, HloBuilder.dims(c.arg(2))[0]));
                            Value expert = bb.take(c.arg(2), bb.reshape(e, 1));
                            Value y = step.apply(bb, expert, c.arg(3));
                            return List.of(
                                    bb.add(c.arg(0), bb.scalar(i32, 1)),
                                    bb.add(c.arg(1), y),
                                    c.arg(2),
                                    c.arg(3));
                        });
        fn.returns(out.get(1));
        byte[] code =
                XlaPrograms.encode(m.build(), XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));
        try (PjrtLoadedExecutable exe =
                client.compile(
                        code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice(device.id()))) {
            List<PjrtBuffer> args = List.of(w, x);
            exe.execute(args).forEach(PjrtBuffer::close);
            long t0 = System.nanoTime();
            for (int i = 0; i < RUNS; i++) {
                try (Arena a = Arena.ofConfined()) {
                    for (PjrtBuffer o : exe.execute(args)) {
                        o.toHost(a);
                        o.close();
                    }
                }
            }
            System.out.printf(
                    "xla step %-34s %7.3f ms/step%n",
                    label, (System.nanoTime() - t0) / 1e6 / RUNS / STEPS);
        }
    }
}
