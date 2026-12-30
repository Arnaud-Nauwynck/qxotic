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
import java.util.function.BiFunction;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_BENCH=1} and a PJRT plugin): one Q4_K matrix-vector product on XLA in
 * several forms — f32 weights, in-program dequant then {@code dot_general}, dequant fused into a
 * multiply + reduce, and the dequant alone — to see what the {@code RAW} mode costs per call.
 */
class QuantXlaBench {

    private static final int N = 9216, K = 2560, RUNS = 20;

    @Test
    void q4kGemv() {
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
            MemorySegment f32 = arena.allocate(4L * N * K, 64);
            MemorySegment x = arena.allocate(4L * K, 64);
            // non-zero x and bf16 weights: the printed sum must agree between plugins
            Random rnd = new Random(2);
            for (long i = 0; i < K; i++) {
                x.setAtIndex(ValueLayout.JAVA_FLOAT, i, rnd.nextFloat() - 0.5f);
            }
            MemorySegment bf16 = arena.allocate(2L * N * K, 64);
            for (long i = 0; i < (long) N * K; i++) {
                bf16.setAtIndex(
                        ValueLayout.JAVA_SHORT,
                        i,
                        (short) (Float.floatToRawIntBits(rnd.nextFloat() - 0.5f) >>> 16));
            }
            PjrtBuffer wRaw =
                    client.bufferFromHost(
                            rawSeg, PjrtBufferType.S8, Quant.storage(f, N, K).dims(), device);
            PjrtBuffer wF32 =
                    client.bufferFromHost(f32, PjrtBufferType.F32, new long[] {N, K}, device);
            PjrtBuffer xb = client.bufferFromHost(x, PjrtBufferType.F32, new long[] {1, K}, device);

            TensorType rawT = Quant.storage(f, N, K);
            TensorType f32T = TensorType.of(FloatType.F32, N, K);
            time(api, client, device, "f32 dot", f32T, wF32, xb, (b, w) -> w, true);
            PjrtBuffer wBf16 =
                    client.bufferFromHost(bf16, PjrtBufferType.BF16, new long[] {N, K}, device);
            time(
                    api,
                    client,
                    device,
                    "bf16 -> f32 dot",
                    TensorType.of(FloatType.BF16, N, K),
                    wBf16,
                    xb,
                    (b, w) -> w,
                    true);
            MemorySegment s8 = arena.allocate((long) N * K, 64);
            for (long i = 0; i < (long) N * K; i++) {
                s8.set(ValueLayout.JAVA_BYTE, i, (byte) rnd.nextInt());
            }
            time(
                    api,
                    client,
                    device,
                    "s8 * s8 -> f32 dot",
                    TensorType.of(IntegerType.I8, N, K),
                    client.bufferFromHost(s8, PjrtBufferType.S8, new long[] {N, K}, device),
                    xb,
                    (b, w) -> {
                        Value f32w = b.convert(w, FloatType.F32);
                        return b.mul(f32w, f32w);
                    },
                    true);
            // qxotic-b1i: a per-row scale, so the fused producer holds a broadcast
            time(
                    api,
                    client,
                    device,
                    "s8 * row scale -> f32 dot",
                    TensorType.of(IntegerType.I8, N, K),
                    client.bufferFromHost(s8, PjrtBufferType.S8, new long[] {N, K}, device),
                    xb,
                    (b, w) -> {
                        Value f32w = b.convert(w, FloatType.F32);
                        // behind a barrier: the slice stays out of the dot fusion
                        Value first = b.slice(w, new long[] {0, 0}, new long[] {N, 1});
                        Value scale =
                                b.optimizationBarrier(
                                                b.convert(b.reshape(first, N), FloatType.F32))
                                        .get(0);
                        return b.mul(f32w, b.broadcastInDim(scale, new long[] {0}, N, K));
                    },
                    true);
            time(api, client, device, "dequant + dot", rawT, wRaw, xb, deq(f), true);
            time(
                    api,
                    client,
                    device,
                    "dequant | barrier | dot",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> b.optimizationBarrier(Quant.dequant(b, f, w)).get(0),
                    true);
            time(
                    api,
                    client,
                    device,
                    "bf16 | barrier | dot",
                    TensorType.of(FloatType.BF16, N, K),
                    wBf16,
                    xb,
                    (b, w) -> b.optimizationBarrier(b.convert(w, FloatType.F32)).get(0),
                    true);
            // qxotic-1t8.4: rank-1 result [N] = W [N,K] . x [K] (the form CpuInstructionFusion lets
            // fuse a producer of W into the dot)
            timeY(
                    api,
                    client,
                    "bf16 -> f32 dot, x [K]",
                    TensorType.of(FloatType.BF16, N, K),
                    wBf16,
                    xb,
                    (b, w, xv) -> gemv1(b, b.convert(w, FloatType.F32), xv));
            timeY(
                    api,
                    client,
                    "dequant + dot, x [K]",
                    rawT,
                    wRaw,
                    xb,
                    (b, w, xv) -> gemv1(b, Quant.dequant(b, f, w), xv));
            time(
                    api,
                    client,
                    device,
                    "dot over decoded blocks",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> Quant.dequantBlocks(b, f, w),
                    false);
            for (long tile : new long[] {32, 128}) {
                timeY(
                        api,
                        client,
                        "tiled dequant + dot " + tile,
                        rawT,
                        wRaw,
                        xb,
                        (b, w, xv) -> Linear.applyTiled(b, xv, f, w, tile));
            }
            time(
                    api,
                    client,
                    device,
                    "dequant alone (sum of W)",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> Quant.dequant(b, f, w),
                    null);
            time(
                    api,
                    client,
                    device,
                    "decoded blocks alone",
                    rawT,
                    wRaw,
                    xb,
                    (b, w) -> Quant.dequantBlocks(b, f, w),
                    null);
        }
    }

    /** {@code W [N,K] . x [K] -> [N]}, returned as {@code [1,N]}. */
    private static Value gemv1(HloBuilder b, Value w, Value x) {
        Value x1 = b.reshape(x, K);
        Value y = b.dotGeneral(w, x1, new long[0], new long[0], new long[] {1}, new long[] {0});
        return b.reshape(y, 1, N);
    }

    private static BiFunction<HloBuilder, Value, Value> deq(Quant.Format f) {
        return (b, w) -> Quant.dequant(b, f, w);
    }

    /**
     * {@code dot}: true dot_general, false over decoded blocks, null: reduce of the weight alone.
     */
    private static void time(
            PjrtApi api,
            PjrtClient client,
            PjrtDevice device,
            String label,
            TensorType wType,
            PjrtBuffer w,
            PjrtBuffer x,
            BiFunction<HloBuilder, Value, Value> weight,
            Boolean dot) {
        timeY(
                api,
                client,
                label,
                wType,
                w,
                x,
                (b, wv, xv) -> {
                    Value dense = weight.apply(b, wv);
                    return dot == null
                            ? b.reduceSum(
                                    dense,
                                    java.util.stream.LongStream.range(
                                                    1, HloBuilder.type(dense).rank())
                                            .toArray())
                            : dot ? Linear.apply(b, xv, dense) : Linear.applyBlocks(b, xv, dense);
                });
    }

    /** The program's output, from the weight and {@code x [1, K]}. */
    private interface Program {
        Value build(HloBuilder b, Value w, Value x);
    }

    private static void timeY(
            PjrtApi api,
            PjrtClient client,
            String label,
            TensorType wType,
            PjrtBuffer w,
            PjrtBuffer x,
            Program program) {
        PjrtDevice device = client.devices().get(0);
        HloModule m = new HloModule("bench");
        HloFunction fn = m.function("main");
        Value wv = fn.arg("w", wType);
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
            long t0 = System.nanoTime();
            for (int i = 0; i < RUNS; i++) {
                try (Arena a = Arena.ofConfined()) {
                    for (PjrtBuffer out : exe.execute(args)) {
                        MemorySegment y = out.toHost(a);
                        sum = 0;
                        for (long j = 0; j < y.byteSize() / 4; j++) {
                            sum += y.getAtIndex(ValueLayout.JAVA_FLOAT, j);
                        }
                        out.close();
                    }
                }
            }
            System.out.printf(
                    "xla q4_k %dx%d %-26s %8.2f ms  sum %.6g%n",
                    N, K, label, (System.nanoTime() - t0) / 1e6 / RUNS, sum);
        }
    }
}
