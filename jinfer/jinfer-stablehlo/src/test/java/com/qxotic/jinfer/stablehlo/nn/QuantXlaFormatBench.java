package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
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
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_BENCH=1} and a PJRT plugin, the one named by {@code JOTA_XLA_PLUGIN}):
 * for every block format, the in-program decode on XLA, checked bit for bit against the Java
 * reference ({@code Convert.copyToF32}), and the time of decode + GEMV {@code W [N,K] . x [K]}.
 * Prints one line per format: {@code fmt-check <format> mismatches=<n>} and {@code fmt-time
 * <format> decode=<ms> gemv=<ms>}. qxotic-1t8.6.
 */
class QuantXlaFormatBench {

    private static final int N = 9216, K = 2560, RUNS = 20;

    @Test
    void everyFormat() {
        assumeTrue(System.getenv("JINFER_HLO_BENCH") != null, "JINFER_HLO_BENCH not set");
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(config);
        try (PjrtClient client = PjrtClient.create(api);
                Arena arena = Arena.ofConfined()) {
            PjrtDevice device = client.devices().get(0);
            for (Quant.Format f : Quant.Format.values()) {
                if (f == Quant.Format.F32 || f == Quant.Format.F16 || f == Quant.Format.BF16) {
                    continue;
                }
                long blocks = (long) N * K / f.elementsPerBlock();
                byte[] raw = QuantTest.randomBlocks(f, blocks, new Random(f.ordinal() * 31L + 7));
                MemorySegment rawSeg =
                        arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
                TensorType st = Quant.storage(f, N, K);
                PjrtBuffer w =
                        client.bufferFromHost(
                                rawSeg, PjrtBufferType.S8, Quant.storage(f, N, K).dims(), device);
                PjrtBuffer x =
                        client.bufferFromHost(
                                arena.allocate(4L * K, 64),
                                PjrtBufferType.F32,
                                new long[] {1, K},
                                device);

                float[] expected = javaDecode(arena, f, raw, blocks);
                float[] actual = xlaDecode(api, client, device, arena, st, f, w, x, expected);
                int mismatches = 0, flushed = 0, otherSubnormal = 0;
                for (int i = 0; i < expected.length; i++) {
                    if (Float.floatToRawIntBits(expected[i])
                            != Float.floatToRawIntBits(actual[i])) {
                        mismatches++;
                        if (expected[i] != 0f && actual[i] == 0f) {
                            flushed++;
                        } else {
                            if (otherSubnormal < 8) {
                                System.out.printf(
                                        "fmt-sample %s i=%d blk=%d within=%d exp=%g act=%g%n",
                                        f,
                                        i,
                                        i / f.elementsPerBlock(),
                                        i % f.elementsPerBlock(),
                                        expected[i],
                                        actual[i]);
                            }
                            otherSubnormal++;
                        }
                    }
                }
                System.out.printf(
                        "fmt-check %s mismatches=%d nonzero-to-zero=%d other=%d%n",
                        f, mismatches, flushed, otherSubnormal);

                double decode = timeProgram(api, client, device, f, st, w, x, false);
                double gemv = timeProgram(api, client, device, f, st, w, x, true);
                System.out.printf("fmt-time %s decode=%.2f gemv=%.2f%n", f, decode, gemv);
            }
        }
    }

    /** Reference decode, as in {@code QuantTest.dequantIsBitExact}. */
    private static float[] javaDecode(Arena arena, Quant.Format f, byte[] raw, long blocks) {
        long n = (long) N * K;
        float[] out = new float[Math.toIntExact(n)];
        MemorySegment src = arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
        MemorySegment dst = arena.allocate(4 * n, 64);
        MemoryView<MemorySegment> sv = Views.wrap(src, QuantTest.dataType(f), Shape.flat(blocks));
        MemoryView<MemorySegment> dv =
                Views.wrap(dst, com.qxotic.jota.DataType.FP32, Shape.flat(n));
        Convert.copyToF32(sv, 0, dv, 0, Math.toIntExact(n));
        MemorySegment.copy(dst, java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, out, 0, out.length);
        return out;
    }

    private static float[] xlaDecode(
            PjrtApi api,
            PjrtClient client,
            PjrtDevice device,
            Arena arena,
            TensorType st,
            Quant.Format f,
            PjrtBuffer w,
            PjrtBuffer x,
            float[] expected) {
        PjrtLoadedExecutable exe = compile(api, client, device, st, f, false);
        try {
            List<PjrtBuffer> args = List.of(w, x);
            MemorySegment seg = null;
            for (PjrtBuffer out : exe.execute(args)) {
                seg = out.toHost(arena);
                out.close();
            }
            float[] r = new float[expected.length];
            MemorySegment.copy(seg, java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, r, 0, r.length);
            return r;
        } finally {
            exe.close();
        }
    }

    private static double timeProgram(
            PjrtApi api,
            PjrtClient client,
            PjrtDevice device,
            Quant.Format f,
            TensorType st,
            PjrtBuffer w,
            PjrtBuffer x,
            boolean gemv) {
        PjrtLoadedExecutable exe = compile(api, client, device, st, f, gemv);
        try {
            List<PjrtBuffer> args = List.of(w, x);
            exe.execute(args).forEach(PjrtBuffer::close);
            long t0 = System.nanoTime();
            for (int i = 0; i < RUNS; i++) {
                try (Arena a = Arena.ofConfined()) {
                    for (PjrtBuffer out : exe.execute(args)) {
                        out.toHost(a);
                        out.close();
                    }
                }
            }
            return (System.nanoTime() - t0) / 1e6 / RUNS;
        } finally {
            exe.close();
        }
    }

    /**
     * Decode alone (returns {@code [N,K]}), or decode then GEMV with {@code x [1,K]} ({@code
     * [1,N]}).
     */
    private static PjrtLoadedExecutable compile(
            PjrtApi api,
            PjrtClient client,
            PjrtDevice device,
            TensorType st,
            Quant.Format f,
            boolean gemv) {
        HloModule m = new HloModule("bench");
        HloFunction fn = m.function("main");
        Value wv = fn.arg("w", st);
        Value xv = fn.arg("x", TensorType.of(FloatType.F32, 1, K));
        HloBuilder b = fn.body();
        Value dense = Quant.dequant(b, f, wv);
        if (gemv) {
            Value x1 = b.reshape(xv, K);
            Value y =
                    b.dotGeneral(
                            dense, x1, new long[0], new long[0], new long[] {1}, new long[] {0});
            fn.returns(b.reshape(y, 1, N));
        } else {
            fn.returns(dense);
        }
        byte[] code =
                XlaPrograms.encode(m.build(), XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));
        return client.compile(
                code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice(device.id()));
    }
}
