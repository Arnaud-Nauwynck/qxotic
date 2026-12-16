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
 * Opt-in ({@code JINFER_HLO_BENCH=1} and a PJRT plugin): one {@link Moe.Impl#LOOP} MoE layer at
 * Qwen4-35B-A3B's shapes ({@code E = 256} experts of {@code 512 × 2048}, gate / up Q4_K, down Q6_K,
 * top 8) on XLA, for {@code prefill_32} ({@code T = 32}) and decode ({@code T = 1}). The 35B runs
 * 40 such layers per call: {@code 40 ×} this time is the MoE share of a call (an upper bound:
 * uniform routing reaches more distinct experts than the model's; {@code BENCH_SKEW=s} draws expert
 * {@code E·u^s} for a hot set).
 */
class MoeLoopXlaBench {

    private static final int E = 256, F = 512, D = 2048, K = 8, RUNS = 10;

    @Test
    void qwen4Layer() {
        assumeTrue(System.getenv("JINFER_HLO_BENCH") != null, "JINFER_HLO_BENCH not set");
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(config);
        Quant.Format q4 = Quant.Format.Q4_K, q6 = Quant.Format.Q6_K;
        Random r = new Random(1);
        long eb4 = (long) E * F * D / q4.elementsPerBlock();
        long eb6 = (long) E * D * F / q6.elementsPerBlock();
        try (PjrtClient client = PjrtClient.create(api);
                Arena arena = Arena.ofConfined()) {
            PjrtDevice device = client.devices().get(0);
            TensorType gt = Quant.storage(q4, E, F, D), dt = Quant.storage(q6, E, D, F);
            PjrtBuffer gate =
                    upload(client, arena, device, QuantTest.randomBlocks(q4, eb4, r, 0.03f), gt);
            PjrtBuffer up =
                    upload(client, arena, device, QuantTest.randomBlocks(q4, eb4, r, 0.03f), gt);
            PjrtBuffer down =
                    upload(client, arena, device, QuantTest.randomBlocks(q6, eb6, r, 0.03f), dt);
            for (int t : new int[] {32, 1}) {
                MemorySegment x = arena.allocate(4L * t * D, 64);
                MemorySegment w = arena.allocate(4L * t * K, 64);
                MemorySegment ex = arena.allocate(4L * t * K, 64);
                for (int i = 0; i < t * D; i++) {
                    x.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float) r.nextGaussian());
                }
                for (int i = 0; i < t; i++) {
                    // BENCH_SKEW=s: expert ~ E·u^s (s > 1 favours low indices, a hot set)
                    double skew =
                            Double.parseDouble(System.getenv().getOrDefault("BENCH_SKEW", "1"));
                    int[] pick =
                            r.doubles()
                                    .mapToInt(u -> (int) (E * Math.pow(u, skew)))
                                    .distinct()
                                    .limit(K)
                                    .toArray();
                    for (int j = 0; j < K; j++) {
                        ex.setAtIndex(ValueLayout.JAVA_INT, i * K + j, pick[j]);
                        w.setAtIndex(ValueLayout.JAVA_FLOAT, i * K + j, 1f / K);
                    }
                }
                List<PjrtBuffer> args =
                        List.of(
                                client.bufferFromHost(
                                        x, PjrtBufferType.F32, new long[] {t, D}, device),
                                client.bufferFromHost(
                                        w, PjrtBufferType.F32, new long[] {t, K}, device),
                                client.bufferFromHost(
                                        ex, PjrtBufferType.S32, new long[] {t, K}, device),
                                gate,
                                up,
                                down);
                if (t == 32) {
                    java.util.Set<Integer> distinct = new java.util.HashSet<>();
                    int[] per = new int[E];
                    for (int i = 0; i < t * K; i++) {
                        distinct.add(ex.getAtIndex(ValueLayout.JAVA_INT, i));
                        per[ex.getAtIndex(ValueLayout.JAVA_INT, i)]++;
                    }
                    int tile = Moe.LOOP_TILE, tiles = 0;
                    for (int c : per) {
                        tiles += (c + tile - 1) / tile;
                    }
                    System.out.printf(
                            "xla moe routing: %d distinct experts, %d tiles of %d%n",
                            distinct.size(), tiles, tile);
                }
                time(api, client, device, t, gt, dt, args, "q4_k/q6_k");
            }
        }
    }

    private static PjrtBuffer upload(
            PjrtClient client, Arena arena, PjrtDevice device, byte[] raw, TensorType t) {
        MemorySegment s = arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
        return client.bufferFromHost(s, PjrtBufferType.S8, t.dims(), device);
    }

    private static Moe.Experts stored(Value s, Quant.Format f) {
        return new Moe.Experts() {
            @Override
            public long count() {
                return E;
            }

            @Override
            public Value all() {
                throw new UnsupportedOperationException();
            }

            @Override
            public Value take(Value indices) {
                throw new UnsupportedOperationException();
            }

            @Override
            public Value stored() {
                return s;
            }

            @Override
            public Value decode(HloBuilder bb, Value rows) {
                return Quant.dequant(bb, f, rows);
            }
        };
    }

    private static void time(
            PjrtApi api,
            PjrtClient client,
            PjrtDevice device,
            int t,
            TensorType gt,
            TensorType dt,
            List<PjrtBuffer> args,
            String label) {
        HloModule m = new HloModule("bench");
        HloFunction fn = m.function("main");
        Value x = fn.arg("x", TensorType.of(FloatType.F32, t, D));
        Value w = fn.arg("w", TensorType.of(FloatType.F32, t, K));
        Value ex = fn.arg("e", TensorType.of(IntegerType.I32, t, K));
        Value g = fn.arg("gate", gt), u = fn.arg("up", gt), d = fn.arg("down", dt);
        HloBuilder b = fn.body();
        fn.returns(
                Moe.experts(
                        b,
                        Moe.Impl.LOOP,
                        x,
                        new Moe.Routing(w, ex),
                        stored(g, Quant.Format.Q4_K),
                        stored(u, Quant.Format.Q4_K),
                        stored(d, Quant.Format.Q6_K)));
        byte[] code =
                XlaPrograms.encode(m.build(), XlaPrograms.Format.PORTABLE, XlaPrograms.target(api));
        long c0 = System.nanoTime();
        try (PjrtLoadedExecutable exe =
                client.compile(
                        code, XlaPrograms.PJRT_FORMAT, CompileOptions.singleDevice(device.id()))) {
            long c1 = System.nanoTime();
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
            System.out.printf(
                    "xla moe loop %-16s T=%-3d %8.2f ms/layer (x40: %6.2f s)  compile %.1f s%n",
                    label,
                    t,
                    (System.nanoTime() - t0) / 1e6 / RUNS,
                    (System.nanoTime() - t0) / 1e9 / RUNS * 40,
                    (c1 - c0) / 1e9);
        }
    }
}
