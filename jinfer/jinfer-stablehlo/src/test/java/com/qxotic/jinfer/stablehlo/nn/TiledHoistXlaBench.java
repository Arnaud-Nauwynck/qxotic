package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_BENCH=1} and a PJRT plugin): the tiled Q4_K matrix-vector product and
 * loop shapes that XLA CPU's small-loop hoisting may or may not compile into one single-threaded
 * kernel (DONE-qwen4exp.md §29, qxotic-1t8.3). Run once as is and once with {@code
 * XLA_FLAGS=--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=0}.
 */
class TiledHoistXlaBench {

    private static final int N = 9216, K = 2560, RUNS = 40;

    @Test
    void tiledGemv() {
        assumeTrue(System.getenv("JINFER_HLO_BENCH") != null, "JINFER_HLO_BENCH not set");
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(config);
        Quant.Format f = Quant.Format.Q4_K;
        byte[] raw =
                QuantTest.randomBlocks(
                        f, (long) N * K / f.elementsPerBlock(), new Random(1), 0.03f);
        try (PjrtClient client = PjrtClient.create(api);
                Arena arena = Arena.ofConfined()) {
            PjrtDevice device = client.devices().get(0);
            MemorySegment rawSeg =
                    arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
            MemorySegment x = arena.allocate(4L * K, 64);
            Random rnd = new Random(2);
            for (long i = 0; i < K; i++) {
                x.setAtIndex(ValueLayout.JAVA_FLOAT, i, rnd.nextFloat() - 0.5f);
            }
            PjrtBuffer w =
                    client.bufferFromHost(
                            rawSeg, PjrtBufferType.S8, Quant.storage(f, N, K).dims(), device);
            PjrtBuffer xb = client.bufferFromHost(x, PjrtBufferType.F32, new long[] {1, K}, device);
            double ref =
                    time(
                            api,
                            client,
                            "untiled dequant + dot",
                            w,
                            xb,
                            (b, wv, xv) -> Linear.apply(b, xv, Quant.dequant(b, f, wv)));
            for (long tile : new long[] {32, 128}) {
                double s =
                        time(
                                api,
                                client,
                                "tiled " + tile,
                                w,
                                xb,
                                (b, wv, xv) -> Linear.applyTiled(b, xv, f, wv, tile));
                assertEquals(ref, s, 1e-3 * Math.abs(ref) + 1);
            }
            for (boolean reduce : new boolean[] {false, true}) {
                for (int groups : new int[] {8, 32, 72}) {
                    double s =
                            time(
                                    api,
                                    client,
                                    "grouped " + groups + (reduce ? " reduce" : " dot"),
                                    w,
                                    xb,
                                    (b, wv, xv) -> grouped(b, f, wv, xv, groups, 32, reduce));
                    assertEquals(ref, s, 1e-3 * Math.abs(ref) + 1);
                }
            }
        }
    }

    /**
     * {@code groups} row groups of the weight, each loop step doing one {@code tile}-row tile of
     * every group: the body holds {@code groups} independent decode-and-multiply chains.
     */
    private static Value grouped(
            HloBuilder b,
            Quant.Format f,
            Value stored,
            Value x,
            int groups,
            long tile,
            boolean reduce) {
        long[] sd = HloBuilder.dims(stored);
        long perGroup = sd[0] / groups;
        long steps = perGroup / tile;
        IntegerType i32 = IntegerType.I32;
        long[] tileDims = sd.clone();
        tileDims[0] = tile;
        List<Value> init = new ArrayList<>();
        init.add(b.scalar(i32, 0));
        init.add(x);
        init.add(stored);
        for (int g = 0; g < groups; g++) {
            init.add(b.constant(TensorType.of(FloatType.F32, steps, tile), 0));
        }
        List<Value> result =
                b.whileLoop(
                        init,
                        c -> c.b().compare(HloBuilder.Cmp.LT, c.arg(0), c.b().scalar(i32, steps)),
                        c -> {
                            HloBuilder bb = c.b();
                            Value step = c.arg(0);
                            Value zero = bb.scalar(i32, 0);
                            Value xv = c.arg(1);
                            List<Value> next = new ArrayList<>();
                            next.add(bb.add(step, bb.scalar(i32, 1)));
                            next.add(xv);
                            next.add(c.arg(2));
                            for (int g = 0; g < groups; g++) {
                                List<Value> at = new ArrayList<>();
                                at.add(
                                        bb.add(
                                                bb.mul(step, bb.scalar(i32, tile)),
                                                bb.scalar(i32, g * perGroup)));
                                for (int i = 1; i < sd.length; i++) {
                                    at.add(zero);
                                }
                                Value w =
                                        Quant.dequant(
                                                bb, f, bb.dynamicSlice(c.arg(2), at, tileDims));
                                Value y =
                                        reduce
                                                ? bb.reduceSum(
                                                        bb.mul(w, bb.broadcastTo(xv, tile, K)), 1)
                                                : bb.dotGeneral(
                                                        w,
                                                        xv,
                                                        new long[0],
                                                        new long[0],
                                                        new long[] {1},
                                                        new long[] {1});
                                next.add(
                                        bb.dynamicUpdateSlice(
                                                c.arg(3 + g),
                                                bb.reshape(y, 1, tile),
                                                List.of(step, zero)));
                            }
                            return next;
                        });
        List<Value> parts = new ArrayList<>();
        for (int g = 0; g < groups; g++) {
            parts.add(b.reshape(result.get(3 + g), 1, perGroup));
        }
        return b.concatenate(1, parts.toArray(Value[]::new));
    }

    private interface Program {
        Value build(HloBuilder b, Value w, Value x);
    }

    /** Median wall time over {@link #RUNS} runs; returns the sum of the output. */
    private static double time(
            PjrtApi api,
            PjrtClient client,
            String label,
            PjrtBuffer w,
            PjrtBuffer x,
            Program program) {
        PjrtDevice device = client.devices().get(0);
        HloModule m = new HloModule("bench");
        HloFunction fn = m.function("main");
        Value wv = fn.arg("w", Quant.storage(Quant.Format.Q4_K, N, K));
        Value xv = fn.arg("x", TensorType.of(FloatType.F32, 1, K));
        HloBuilder b = fn.body();
        fn.returns(program.build(b, wv, xv));
        byte[] code =
                XlaPrograms.encode(m.build(), XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));
        try (PjrtLoadedExecutable exe =
                client.compile(
                        code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice(device.id()))) {
            List<PjrtBuffer> args = List.of(w, x);
            exe.execute(args).forEach(PjrtBuffer::close);
            double sum = 0;
            long[] nanos = new long[RUNS];
            for (int i = 0; i < RUNS; i++) {
                try (Arena a = Arena.ofConfined()) {
                    long t0 = System.nanoTime();
                    for (PjrtBuffer out : exe.execute(args)) {
                        MemorySegment y = out.toHost(a);
                        nanos[i] = System.nanoTime() - t0;
                        sum = 0;
                        for (long j = 0; j < y.byteSize() / 4; j++) {
                            sum += y.getAtIndex(ValueLayout.JAVA_FLOAT, j);
                        }
                        out.close();
                    }
                }
            }
            Arrays.sort(nanos);
            System.out.printf(
                    "hoist %-24s median %8.2f ms  min %8.2f ms  sum %.6g%n",
                    label, nanos[RUNS / 2] / 1e6, nanos[0] / 1e6, sum);
            return sum;
        }
    }
}
