package com.qxotic.jinfer.stablehlo.models.gemma4;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Activations;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.Rope;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.LlmProgram;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.program.WeightValues;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Function;

/**
 * The Gemma 4 SigLIP-style vision tower of a {@code gemma4v} mmproj as its own program (the {@code
 * @vision} program of the plan, G9), mirroring {@code Gemma4Vision.encode} of {@code
 * jinfer-gemma4}.
 *
 * <p>Each {@code vision_N} entry ({@link EntryPoint.Kind#VISION}, {@code N} patches, a multiple of
 * {@code merge²}) is stateless:
 *
 * <pre>
 * (weights...,
 *  patches: tensor&lt;N x 3·p² x f32&gt;   im2col rows, [channel][ky][kx], pixels in [−1, 1]
 *  coords:  tensor&lt;N x 2 x i32&gt;      (x, y) patch column and row
 *  count:   tensor&lt;i32&gt;)             real patches; the others are padding
 *  -&gt; (rows: tensor&lt;N/merge² x modelDim x f32&gt;)
 * </pre>
 *
 * Patches come in merge-block-major order ({@code merge²} consecutive rows per pooled cell, cells
 * raster), so the {@code merge × merge} mean pool is a reshape; attention is bidirectional, so the
 * order changes nothing else. Image sizing, resizing and im2col are host work ({@link
 * Gemma4VisionInputs}). Padding patches ({@code ≥ count}) are masked out as attention keys.
 *
 * <p>The Gemma 4 QAT clamps ({@code <linear>.input_min / input_max / output_min / output_max},
 * f32 scalars, {@code Clamped}) are weight slots when the mmproj has them ({@link Config#clamps}),
 * as are {@code v.std_bias / v.std_scale} ({@link Config#standardize}).
 */
public final class Gemma4VisionHloExporter {

    private Gemma4VisionHloExporter() {}

    /** The architecture of the program's manifest. */
    public static final String ARCHITECTURE = "gemma4v";

    static final String PATCH = "v.patch_embd.weight";
    static final String POSITION = "v.position_embd.weight";
    static final String PROJECTION = "mm.input_projection";

    /** {@code Gemma4Vision.ROPE_THETA}. */
    static final float ROPE_THETA = 100f;

    private static final String[] BOUNDS = {
        ".input_min", ".input_max", ".output_min", ".output_max"
    };

    /**
     * Tower geometry: {@code positionSize} rows per axis in the position table ({@code [2,
     * positionSize, visionDim]}); {@code clamps}: the names of the clamp scalars the mmproj has;
     * {@code standardize}: whether it has {@code v.std_bias} and {@code v.std_scale}.
     */
    public record Config(
            int patchSize,
            int visionDim,
            int headCount,
            int ffnDim,
            int layerCount,
            int modelDim,
            int merge,
            int positionSize,
            float normEps,
            Set<String> clamps,
            boolean standardize) {

        public Config {
            if (patchSize <= 0
                    || visionDim <= 0
                    || headCount <= 0
                    || ffnDim <= 0
                    || layerCount <= 0
                    || modelDim <= 0
                    || merge <= 0
                    || positionSize <= 0
                    || !(normEps > 0f)) {
                throw new IllegalArgumentException("invalid vision geometry");
            }
            if (visionDim % headCount != 0 || (visionDim / headCount) % 4 != 0) {
                throw new IllegalArgumentException(
                        "head size "
                                + visionDim
                                + "/"
                                + headCount
                                + " must be an integer divisible by 4");
            }
            clamps = Set.copyOf(clamps);
            Set<String> known = new TreeSet<>();
            for (String linear : linears(layerCount)) {
                for (String bound : BOUNDS) {
                    known.add(linear + bound);
                }
            }
            for (String name : clamps) {
                if (!known.contains(name)) {
                    throw new IllegalArgumentException("not a clamp scalar: " + name);
                }
            }
        }

        /** No clamps, no standardization. */
        public Config(
                int patchSize,
                int visionDim,
                int headCount,
                int ffnDim,
                int layerCount,
                int modelDim,
                int merge,
                int positionSize,
                float normEps) {
            this(
                    patchSize,
                    visionDim,
                    headCount,
                    ffnDim,
                    layerCount,
                    modelDim,
                    merge,
                    positionSize,
                    normEps,
                    Set.of(),
                    false);
        }

        public int headDim() {
            return visionDim / headCount;
        }

        /** Elements of one im2col row: {@code 3 · p²}. */
        public int patchVector() {
            return 3 * patchSize * patchSize;
        }

        /** Patches per pooled row: {@code merge²}. */
        public int cell() {
            return merge * merge;
        }

        /**
         * The geometry an mmproj states (same keys and defaults as {@code Gemma4Vision.loadModel});
         * {@code positionSize} from {@code v.position_embd.weight}'s middle axis, the clamps and
         * the standardization from {@code tensorNames}.
         */
        public static Config of(GGUF gguf, int positionSize, Set<String> tensorNames) {
            String type = gguf.getStringOrDefault("clip.vision.projector_type", "");
            if (!ARCHITECTURE.equals(type)) {
                throw new IllegalArgumentException(
                        "vision projector '" + type + "' is not " + ARCHITECTURE);
            }
            int layers = gguf.getValueOrDefault(int.class, "clip.vision.block_count", 16);
            Set<String> clamps = new TreeSet<>();
            for (String linear : linears(layers)) {
                for (String bound : BOUNDS) {
                    if (tensorNames.contains(linear + bound)) {
                        clamps.add(linear + bound);
                    }
                }
            }
            boolean bias = tensorNames.contains("v.std_bias");
            if (bias != tensorNames.contains("v.std_scale")) {
                throw new IllegalArgumentException(
                        "v.std_bias and v.std_scale must come as a pair");
            }
            return new Config(
                    gguf.getValueOrDefault(int.class, "clip.vision.patch_size", 16),
                    gguf.getValueOrDefault(int.class, "clip.vision.embedding_length", 768),
                    gguf.getValueOrDefault(int.class, "clip.vision.attention.head_count", 12),
                    gguf.getValueOrDefault(int.class, "clip.vision.feed_forward_length", 3072),
                    layers,
                    gguf.getValueOrDefault(int.class, "clip.vision.projection_dim", 1536),
                    Math.max(
                            1,
                            gguf.getValueOrDefault(int.class, "clip.vision.proj_scale_factor", 3)),
                    positionSize,
                    gguf.getValueOrDefault(
                            float.class, "clip.vision.attention.layer_norm_epsilon", 1e-6f),
                    clamps,
                    bias);
        }
    }

    /**
     * {@code patchCounts}: one {@code vision_N} entry per count (a positive multiple of {@code
     * merge²}, checked at {@link #export}); {@code weightType}: the storage of the matrices ({@code
     * F32}, {@code F16} or {@code BF16}; norms, the position table, clamps and the standardization
     * stay f32 as the Java tower reads them); {@code rationalTanh}: the FFN's GELU through jinfer's
     * rational tanh ({@link Activations#tanhRational}), the Java tower's exact function, instead of
     * {@code tanh}.
     */
    public record Options(int[] patchCounts, ElementType weightType, boolean rationalTanh) {

        public Options {
            patchCounts = patchCounts.clone();
            if (patchCounts.length == 0) {
                throw new IllegalArgumentException("no vision entries");
            }
            for (int n : patchCounts) {
                if (n <= 0) {
                    throw new IllegalArgumentException("vision entry of " + n + " patches");
                }
            }
            if (Arrays.stream(patchCounts).distinct().count() != patchCounts.length) {
                throw new IllegalArgumentException(
                        "duplicate vision entries " + Arrays.toString(patchCounts));
            }
        }

        /** F32 weights, exact {@code tanh}. */
        public Options(int... patchCounts) {
            this(patchCounts, FloatType.F32, false);
        }

        @Override
        public int[] patchCounts() {
            return patchCounts.clone();
        }

        /** These options with jinfer's rational tanh in the GELU. */
        public Options withRationalTanh() {
            return new Options(patchCounts, weightType, true);
        }

        Quant.Format format(String name) {
            boolean matrix =
                    name.endsWith(".weight")
                            && !name.contains("norm")
                            && !name.contains(".ln")
                            && !name.equals(POSITION);
            return matrix ? Quant.Format.of(weightType) : Quant.Format.F32;
        }
    }

    /**
     * The clamped linears, in slot order: {@code v.blk.L.{attn_q, …, ffn_down}}, the projection.
     */
    static List<String> linears(int layers) {
        List<String> names = new ArrayList<>();
        for (int l = 0; l < layers; l++) {
            String p = "v.blk." + l + ".";
            for (String s :
                    new String[] {
                        "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"
                    }) {
                names.add(p + s);
            }
        }
        names.add(PROJECTION);
        return names;
    }

    /** The weight slots, named after the mmproj's tensors. */
    public static List<Slot> weights(Config c, Function<String, Quant.Format> format) {
        int d = c.visionDim(), hd = c.headDim(), f = c.ffnDim();
        List<Slot> w = new ArrayList<>();
        w.add(LlmProgram.weightSlot(format, PATCH, d, c.patchVector()));
        w.add(LlmProgram.weightSlot(format, POSITION, 2, c.positionSize(), d));
        if (c.standardize()) {
            w.add(LlmProgram.weightSlot(format, "v.std_bias", d));
            w.add(LlmProgram.weightSlot(format, "v.std_scale", d));
        }
        for (int l = 0; l < c.layerCount(); l++) {
            String p = "v.blk." + l + ".";
            w.add(LlmProgram.weightSlot(format, p + "ln1.weight", d));
            w.add(LlmProgram.weightSlot(format, p + "ln2.weight", d));
            w.add(LlmProgram.weightSlot(format, p + "attn_post_norm.weight", d));
            w.add(LlmProgram.weightSlot(format, p + "ffn_post_norm.weight", d));
            w.add(LlmProgram.weightSlot(format, p + "attn_q_norm.weight", hd));
            w.add(LlmProgram.weightSlot(format, p + "attn_k_norm.weight", hd));
            clamped(w, c, format, p + "attn_q", d, d);
            clamped(w, c, format, p + "attn_k", d, d);
            clamped(w, c, format, p + "attn_v", d, d);
            clamped(w, c, format, p + "attn_out", d, d);
            clamped(w, c, format, p + "ffn_gate", f, d);
            clamped(w, c, format, p + "ffn_up", f, d);
            clamped(w, c, format, p + "ffn_down", d, f);
        }
        clamped(w, c, format, PROJECTION, c.modelDim(), d);
        return w;
    }

    private static void clamped(
            List<Slot> w,
            Config c,
            Function<String, Quant.Format> format,
            String base,
            int out,
            int in) {
        w.add(LlmProgram.weightSlot(format, base + ".weight", out, in));
        for (String bound : BOUNDS) {
            if (c.clamps().contains(base + bound)) {
                w.add(LlmProgram.weightSlot(format, base + bound, 1));
            }
        }
    }

    /** The program and its manifest (context capacity 0: no state, no positions). */
    public static ExportedModel export(Config c, Options options) {
        for (int n : options.patchCounts()) {
            if (n % c.cell() != 0) {
                throw new IllegalArgumentException(
                        "vision entry of "
                                + n
                                + " patches: not a multiple of merge² = "
                                + c.cell());
            }
        }
        Function<String, Quant.Format> format = options::format;
        List<Slot> weights = weights(c, format);
        HloModule module = new HloModule(ARCHITECTURE);
        List<EntryPoint> entries = new ArrayList<>();
        for (int n : options.patchCounts()) {
            String name = "vision_" + n;
            entries.add(new EntryPoint(name, n, true, EntryPoint.Kind.VISION));
            HloFunction f = module.function(name);
            Map<String, Value> args = new HashMap<>();
            for (Slot s : weights) {
                args.put(s.name(), f.arg(s.name(), s.type()));
            }
            Value patches = f.arg("patches", TensorType.of(FloatType.F32, n, c.patchVector()));
            Value coords = f.arg("coords", TensorType.of(IntegerType.I32, n, 2));
            Value count = f.arg("count", TensorType.of(IntegerType.I32));
            HloBuilder b = f.body();
            WeightValues w = new WeightValues(b, args, format);
            f.returns(tower(b, w, c, options.rationalTanh(), n, patches, coords, count));
        }
        return new ExportedModel(
                module.build(), new ProgramManifest(ARCHITECTURE, 0, weights, List.of(), entries));
    }

    /** {@code Gemma4Vision.encode} from the im2col rows on: {@code [n / merge², modelDim]}. */
    static Value tower(
            HloBuilder b,
            WeightValues w,
            Config c,
            boolean rational,
            int n,
            Value patches,
            Value coords,
            Value count) {
        int d = c.visionDim(), hd = c.headDim(), heads = c.headCount();
        double eps = c.normEps();
        Value column = b.reshape(b.sliceAxis(coords, 1, 0, 1), n);
        Value row = b.reshape(b.sliceAxis(coords, 1, 1, 2), n);

        // patch embedding (no bias), then the separable grid positions: table[x] + table[P + y]
        Value x = w.linear(PATCH, patches);
        Value table = b.reshape(w.get(POSITION), 2L * c.positionSize(), d);
        Value rowIndex = b.add(row, b.splatLike(row, c.positionSize()));
        x = b.add(b.add(x, b.take(table, column)), b.take(table, rowIndex));

        // 2-D RoPE: the head's first half rotates by column, the second by row (NeoX within each
        // half, hd/4 lanes, theta 100)
        Rope.Tables tables = Rope.Tables.of(RoPE.plain(hd / 2, ROPE_THETA), hd / 4);
        Value[] byColumn = Rope.cosSin(b, column, tables);
        Value[] byRow = Rope.cosSin(b, row, tables);

        Value keyMask =
                b.compare(
                        Cmp.LT,
                        b.iota(IntegerType.I32, 2, heads, n, n),
                        b.broadcastTo(count, heads, n, n));
        Value negInf = b.constant(TensorType.of(FloatType.F32, heads, n, n), -1e30);

        for (int l = 0; l < c.layerCount(); l++) {
            String p = "v.blk." + l + ".";
            Value h = Norm.rms(b, x, w.get(p + "ln1.weight"), eps);
            Value q = heads(b, clampedLinear(b, w, c, p + "attn_q", h), c);
            Value k = heads(b, clampedLinear(b, w, c, p + "attn_k", h), c);
            Value v = heads(b, clampedLinear(b, w, c, p + "attn_v", h), c);
            q = rope2d(b, Norm.rms(b, q, w.get(p + "attn_q_norm.weight"), eps), byColumn, byRow);
            k = rope2d(b, Norm.rms(b, k, w.get(p + "attn_k_norm.weight"), eps), byColumn, byRow);
            v = Norm.rmsNoWeight(b, v, eps);
            // scores [H, n(query), n(key)], scale 1 (q and k are normalized)
            Value s =
                    b.dotGeneral(
                            q, k, new long[] {1}, new long[] {1}, new long[] {2}, new long[] {2});
            s = b.select(keyMask, s, negInf);
            Value max = b.reduceMax(s, 2);
            Value e = b.exp(b.sub(s, b.broadcastInDim(max, new long[] {0, 1}, heads, n, n)));
            Value sum = b.reduceSum(e, 2);
            Value pr = b.div(e, b.broadcastInDim(sum, new long[] {0, 1}, heads, n, n));
            Value o =
                    b.dotGeneral(
                            pr, v, new long[] {0}, new long[] {1}, new long[] {2}, new long[] {0});
            o = b.reshape(b.transpose(o, 1, 0, 2), n, d);
            Value attention = clampedLinear(b, w, c, p + "attn_out", o);
            x = b.add(x, Norm.rms(b, attention, w.get(p + "attn_post_norm.weight"), eps));

            h = Norm.rms(b, x, w.get(p + "ln2.weight"), eps);
            Value gate = clampedLinear(b, w, c, p + "ffn_gate", h);
            Value up = clampedLinear(b, w, c, p + "ffn_up", h);
            Value down =
                    clampedLinear(
                            b,
                            w,
                            c,
                            p + "ffn_down",
                            Activations.geluMultiply(b, gate, up, rational));
            x = b.add(x, Norm.rms(b, down, w.get(p + "ffn_post_norm.weight"), eps));
        }

        // merge x merge mean pool (cells are merge² consecutive rows), × √d, standardization,
        // unweighted RMS norm, the clamped input projection
        int cells = n / c.cell();
        Value pooled =
                b.mulScalar(b.reduceSum(b.reshape(x, cells, c.cell(), d), 1), 1.0 / c.cell());
        pooled = b.mulScalar(pooled, (float) Math.sqrt(d));
        if (c.standardize()) {
            pooled =
                    b.mul(
                            b.sub(pooled, b.broadcastTo(w.get("v.std_bias"), cells, d)),
                            b.broadcastTo(w.get("v.std_scale"), cells, d));
        }
        pooled = Norm.rmsNoWeight(b, pooled, eps);
        return clampedLinear(b, w, c, PROJECTION, pooled);
    }

    /** {@code Clamped.gemm}: input clamp, {@code x · Wᵀ}, output clamp (each when present). */
    static Value clampedLinear(HloBuilder b, WeightValues w, Config c, String base, Value x) {
        x = clamp(b, w, c, base + ".input_min", base + ".input_max", x);
        return clamp(
                b, w, c, base + ".output_min", base + ".output_max", w.linear(base + ".weight", x));
    }

    private static Value clamp(
            HloBuilder b, WeightValues w, Config c, String min, String max, Value x) {
        long[] d = HloBuilder.dims(x);
        if (c.clamps().contains(min)) {
            x = b.max(x, b.broadcastTo(b.reshape(w.get(min)), d));
        }
        if (c.clamps().contains(max)) {
            x = b.min(x, b.broadcastTo(b.reshape(w.get(max)), d));
        }
        return x;
    }

    /** {@code Gemma4Vision.rope2d} on {@code [n, H, hd]}. */
    private static Value rope2d(HloBuilder b, Value x, Value[] byColumn, Value[] byRow) {
        long hd = HloBuilder.dims(x)[2];
        Value first = Rope.neox(b, b.sliceAxis(x, 2, 0, hd / 2), byColumn[0], byColumn[1]);
        Value second = Rope.neox(b, b.sliceAxis(x, 2, hd / 2, hd), byRow[0], byRow[1]);
        return b.concatenate(2, first, second);
    }

    private static Value heads(HloBuilder b, Value x, Config c) {
        return b.reshape(x, HloBuilder.dims(x)[0], c.headCount(), c.headDim());
    }
}
