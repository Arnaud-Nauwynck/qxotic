package com.qxotic.jinfer.stablehlo.models.qwen35;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloBuilder.Cmp;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Activations;
import com.qxotic.jinfer.stablehlo.nn.Linear;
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
import java.util.function.Function;

/**
 * The Qwen3-VL vision tower and 2×2 merger of a Qwen3.5 mmproj ({@code projector_type =
 * qwen3vl_merger}) as its own program: the {@code @vision} program of the plan (G9), mirroring
 * {@code Qwen35Vision.encode} of {@code jinfer-qwen35}.
 *
 * <p>Each {@code vision_N} entry ({@link EntryPoint.Kind#VISION}, {@code N} patches, a multiple of
 * 4) is stateless:
 *
 * <pre>
 * (weights...,
 *  patches:   tensor&lt;N x 3·p² x f32&gt;   im2col rows, [channel][ky][kx], normalized pixels
 *  posIndex:  tensor&lt;N x 4 x i32&gt;      rows of v.position_embd.weight to blend
 *  posWeight: tensor&lt;N x 4 x f32&gt;      their bilinear weights
 *  coords:    tensor&lt;N x 2 x i32&gt;      (y, x) patch coordinates, the vision M-RoPE positions
 *  count:     tensor&lt;i32&gt;)             real patches; the others are padding
 *  -&gt; (rows: tensor&lt;N/4 x modelDim x f32&gt;)
 * </pre>
 *
 * Patches come in the tower's 2×2-block-major order (four consecutive rows per merged cell), so the
 * merger is a reshape. Image sizing, normalization, im2col and the bilinear resize's indices and
 * weights are host work ({@code serve.HloQwen35Vision}); the program does every matrix product.
 * Padding patches ({@code ≥ count}, a multiple of 4) are masked out as attention keys, so the first
 * {@code count / 4} rows do not depend on them.
 */
public final class Qwen35VisionHloExporter {

    private Qwen35VisionHloExporter() {}

    /** The architecture of the program's manifest. */
    public static final String ARCHITECTURE = "qwen3vl_merger";

    /**
     * Tower geometry: {@code positionSide²} rows in the position table, {@code projectorDim} the
     * width of {@code mm.0}'s output.
     */
    public record Config(
            int patchSize,
            int visionDim,
            int modelDim,
            int headCount,
            int ffnDim,
            int layerCount,
            int positionSide,
            int projectorDim,
            float normEps) {

        public Config {
            if (patchSize <= 0
                    || visionDim <= 0
                    || modelDim <= 0
                    || headCount <= 0
                    || ffnDim <= 0
                    || layerCount <= 0
                    || positionSide <= 0
                    || projectorDim <= 0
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
        }

        public int headDim() {
            return visionDim / headCount;
        }

        /** Elements of one im2col row: {@code 3 · p²}. */
        public int patchVector() {
            return 3 * patchSize * patchSize;
        }

        /**
         * The geometry an mmproj states (same keys and defaults as {@code Qwen35Vision.loadModel});
         * {@code projectorDim} from {@code mm.0.weight}'s rows ({@code projectorRows}).
         */
        public static Config of(GGUF gguf, int positionRows, int projectorRows) {
            String type =
                    gguf.getStringOrDefault(
                            "clip.vision.projector_type",
                            gguf.getStringOrDefault("clip.projector_type", ""));
            if (!ARCHITECTURE.equals(type)) {
                throw new IllegalArgumentException(
                        "vision projector '" + type + "' is not " + ARCHITECTURE);
            }
            int merge = gguf.getValueOrDefault(int.class, "clip.vision.spatial_merge_size", 2);
            if (merge != 2) {
                throw new IllegalArgumentException("spatial merge " + merge + ", expected 2");
            }
            int visionDim = gguf.getValueOrDefault(int.class, "clip.vision.embedding_length", 1152);
            int side = (int) Math.sqrt(positionRows);
            if (side * side != positionRows) {
                throw new IllegalArgumentException(
                        positionRows + " position rows: not a square grid");
            }
            return new Config(
                    gguf.getValueOrDefault(int.class, "clip.vision.patch_size", 16),
                    visionDim,
                    gguf.getValueOrDefault(int.class, "clip.vision.projection_dim", visionDim),
                    gguf.getValueOrDefault(int.class, "clip.vision.attention.head_count", 16),
                    gguf.getValueOrDefault(int.class, "clip.vision.feed_forward_length", 4304),
                    gguf.getValueOrDefault(int.class, "clip.vision.block_count", 27),
                    side,
                    projectorRows,
                    gguf.getValueOrDefault(
                            float.class, "clip.vision.attention.layer_norm_epsilon", 1e-6f));
        }
    }

    /**
     * {@code patchCounts}: one {@code vision_N} entry per count (a multiple of 4); {@code
     * weightType}: the storage of the float weight arguments ({@code F32}, {@code F16} or {@code
     * BF16}; the position table and biases stay f32 as the Java tower reads them); {@code
     * rationalTanh}: the GELUs use jinfer's rational tanh, as {@code Qwen35Vision}'s vector kernel
     * ({@code Activations.geluInPlace}) does, else the exact {@code tanh} of its scalar path.
     */
    public record Options(int[] patchCounts, ElementType weightType, boolean rationalTanh) {

        public Options {
            patchCounts = patchCounts.clone();
            if (patchCounts.length == 0) {
                throw new IllegalArgumentException("no vision entries");
            }
            for (int n : patchCounts) {
                if (n < 4 || n % 4 != 0) {
                    throw new IllegalArgumentException(
                            "vision entry of " + n + " patches: not a positive multiple of 4");
                }
            }
            if (Arrays.stream(patchCounts).distinct().count() != patchCounts.length) {
                throw new IllegalArgumentException(
                        "duplicate vision entries " + Arrays.toString(patchCounts));
            }
        }

        /** The rational tanh of the Java tower's vector path. */
        public Options(int[] patchCounts, ElementType weightType) {
            this(patchCounts, weightType, true);
        }

        /** F32 weights, the rational tanh. */
        public Options(int... patchCounts) {
            this(patchCounts, FloatType.F32);
        }

        @Override
        public int[] patchCounts() {
            return patchCounts.clone();
        }

        Quant.Format format(String name) {
            return name.endsWith(".bias")
                            || name.equals(POSITION)
                            || name.contains(".ln")
                            || name.startsWith("v.post_ln")
                    ? Quant.Format.F32
                    : Quant.Format.of(weightType);
        }
    }

    static final String POSITION = "v.position_embd.weight";

    /** The weight slots, named after the mmproj's tensors. */
    public static List<Slot> weights(Config c, Function<String, Quant.Format> format) {
        int d = c.visionDim();
        List<Slot> w = new ArrayList<>();
        w.add(LlmProgram.weightSlot(format, "v.patch_embd.weight", d, c.patchVector()));
        w.add(LlmProgram.weightSlot(format, "v.patch_embd.weight.1", d, c.patchVector()));
        w.add(LlmProgram.weightSlot(format, "v.patch_embd.bias", d));
        w.add(
                LlmProgram.weightSlot(
                        format, POSITION, (long) c.positionSide() * c.positionSide(), d));
        for (int l = 0; l < c.layerCount(); l++) {
            String p = "v.blk." + l + ".";
            w.add(LlmProgram.weightSlot(format, p + "ln1.weight", d));
            w.add(LlmProgram.weightSlot(format, p + "ln1.bias", d));
            w.add(LlmProgram.weightSlot(format, p + "attn_qkv.weight", 3L * d, d));
            w.add(LlmProgram.weightSlot(format, p + "attn_qkv.bias", 3L * d));
            w.add(LlmProgram.weightSlot(format, p + "attn_out.weight", d, d));
            w.add(LlmProgram.weightSlot(format, p + "attn_out.bias", d));
            w.add(LlmProgram.weightSlot(format, p + "ln2.weight", d));
            w.add(LlmProgram.weightSlot(format, p + "ln2.bias", d));
            w.add(LlmProgram.weightSlot(format, p + "ffn_up.weight", c.ffnDim(), d));
            w.add(LlmProgram.weightSlot(format, p + "ffn_up.bias", c.ffnDim()));
            w.add(LlmProgram.weightSlot(format, p + "ffn_down.weight", d, c.ffnDim()));
            w.add(LlmProgram.weightSlot(format, p + "ffn_down.bias", d));
        }
        w.add(LlmProgram.weightSlot(format, "v.post_ln.weight", d));
        w.add(LlmProgram.weightSlot(format, "v.post_ln.bias", d));
        w.add(LlmProgram.weightSlot(format, "mm.0.weight", c.projectorDim(), 4L * d));
        w.add(LlmProgram.weightSlot(format, "mm.0.bias", c.projectorDim()));
        w.add(LlmProgram.weightSlot(format, "mm.2.weight", c.modelDim(), c.projectorDim()));
        w.add(LlmProgram.weightSlot(format, "mm.2.bias", c.modelDim()));
        return w;
    }

    /** The program and its manifest (context capacity 0: no state, no positions). */
    public static ExportedModel export(Config c, Options options) {
        Function<String, Quant.Format> format = options::format;
        List<Slot> weights = weights(c, format);
        HloModule module = new HloModule(ARCHITECTURE);
        List<EntryPoint> entries = new ArrayList<>();
        for (int n : options.patchCounts()) {
            String name = "vision_" + n;
            entries.add(new EntryPoint(name, n, true, EntryPoint.Kind.VISION));
            entry(module.function(name), c, weights, format, n, options.rationalTanh());
        }
        return new ExportedModel(
                module.build(), new ProgramManifest(ARCHITECTURE, 0, weights, List.of(), entries));
    }

    private static void entry(
            HloFunction f,
            Config c,
            List<Slot> weightSlots,
            Function<String, Quant.Format> format,
            int n,
            boolean rational) {
        Map<String, Value> args = new HashMap<>();
        for (Slot s : weightSlots) {
            args.put(s.name(), f.arg(s.name(), s.type()));
        }
        Value patches = f.arg("patches", TensorType.of(FloatType.F32, n, c.patchVector()));
        Value posIndex = f.arg("posIndex", TensorType.of(IntegerType.I32, n, 4));
        Value posWeight = f.arg("posWeight", TensorType.of(FloatType.F32, n, 4));
        Value coords = f.arg("coords", TensorType.of(IntegerType.I32, n, 2));
        Value count = f.arg("count", TensorType.of(IntegerType.I32));
        HloBuilder b = f.body();
        WeightValues w = new WeightValues(b, args, format);
        f.returns(tower(b, w, c, n, patches, posIndex, posWeight, coords, count, rational));
    }

    /** {@code Qwen35Vision.encode} from the im2col rows on: {@code [n/4, modelDim]}. */
    static Value tower(
            HloBuilder b,
            WeightValues w,
            Config c,
            int n,
            Value patches,
            Value posIndex,
            Value posWeight,
            Value coords,
            Value count,
            boolean rational) {
        int d = c.visionDim();
        // patch embedding: two kernels summed, the bias, the blended position rows
        Value x =
                b.add(
                        w.linear("v.patch_embd.weight", patches),
                        w.linear("v.patch_embd.weight.1", patches));
        x = b.add(x, b.broadcastTo(w.get("v.patch_embd.bias"), n, d));
        Value corners = w.rows(POSITION, b.reshape(posIndex, 4L * n)); // [4n, d]
        Value blended =
                b.reduceSum(
                        b.mul(
                                b.reshape(corners, n, 4, d),
                                b.broadcastInDim(posWeight, new long[] {0, 1}, n, 4, d)),
                        1);
        x = b.add(x, blended);

        // vision M-RoPE: lanes [0, hd/4) rotate by y, [hd/4, hd/2) by x, each section's theta
        // restarting at base^0 (ggml_rope_multi with n_dims = hd/2)
        int hd = c.headDim(), quarter = hd / 4;
        float[] freq = new float[hd / 2];
        int[] section = new int[hd / 2];
        for (int j = 0; j < hd / 2; j++) {
            int k = j < quarter ? j : j - quarter;
            freq[j] = (float) Math.pow(10000.0, -2.0 * k / (hd / 2.0));
            section[j] = j < quarter ? 0 : 1;
        }
        Value[] cs = Rope.cosSinSections(b, coords, section, new Rope.Tables(freq, 1f));
        // keys at or past count are padding: masked out of every row's softmax
        Value keyMask =
                b.compare(
                        Cmp.LT,
                        b.iota(IntegerType.I32, 2, c.headCount(), n, n),
                        b.broadcastTo(count, c.headCount(), n, n));
        Value negInf = b.constant(TensorType.of(FloatType.F32, c.headCount(), n, n), -1e30);
        double scale = 1.0 / Math.sqrt(hd);

        for (int l = 0; l < c.layerCount(); l++) {
            String p = "v.blk." + l + ".";
            Value h = Norm.layer(b, x, w.get(p + "ln1.weight"), w.get(p + "ln1.bias"), c.normEps());
            Value qkv =
                    Linear.apply(b, h, w.get(p + "attn_qkv.weight"), w.get(p + "attn_qkv.bias"));
            Value q = Rope.neox(b, heads(b, b.sliceAxis(qkv, 1, 0, d), c), cs[0], cs[1]);
            Value k = Rope.neox(b, heads(b, b.sliceAxis(qkv, 1, d, 2L * d), c), cs[0], cs[1]);
            Value v = heads(b, b.sliceAxis(qkv, 1, 2L * d, 3L * d), c);
            // scores [H, n(query), n(key)]
            Value s =
                    b.mulScalar(
                            b.dotGeneral(
                                    q,
                                    k,
                                    new long[] {1},
                                    new long[] {1},
                                    new long[] {2},
                                    new long[] {2}),
                            scale);
            s = b.select(keyMask, s, negInf);
            Value max = b.reduceMax(s, 2);
            Value e =
                    b.exp(b.sub(s, b.broadcastInDim(max, new long[] {0, 1}, c.headCount(), n, n)));
            Value sum = b.reduceSum(e, 2);
            Value pr = b.div(e, b.broadcastInDim(sum, new long[] {0, 1}, c.headCount(), n, n));
            // [H, n, hd] -> [n, H, hd] -> [n, d]
            Value o =
                    b.dotGeneral(
                            pr, v, new long[] {0}, new long[] {1}, new long[] {2}, new long[] {0});
            o = b.reshape(b.transpose(o, 1, 0, 2), n, d);
            x =
                    b.add(
                            x,
                            Linear.apply(
                                    b,
                                    o,
                                    w.get(p + "attn_out.weight"),
                                    w.get(p + "attn_out.bias")));

            h = Norm.layer(b, x, w.get(p + "ln2.weight"), w.get(p + "ln2.bias"), c.normEps());
            Value up = Linear.apply(b, h, w.get(p + "ffn_up.weight"), w.get(p + "ffn_up.bias"));
            x =
                    b.add(
                            x,
                            Linear.apply(
                                    b,
                                    Activations.gelu(b, up, rational),
                                    w.get(p + "ffn_down.weight"),
                                    w.get(p + "ffn_down.bias")));
        }

        x = Norm.layer(b, x, w.get("v.post_ln.weight"), w.get("v.post_ln.bias"), c.normEps());
        // 2x2-block-major rows: each merged cell is four consecutive rows
        Value merged = b.reshape(x, n / 4, 4L * d);
        Value hidden =
                Activations.gelu(
                        b,
                        Linear.apply(b, merged, w.get("mm.0.weight"), w.get("mm.0.bias")),
                        rational);
        return Linear.apply(b, hidden, w.get("mm.2.weight"), w.get("mm.2.bias"));
    }

    private static Value heads(HloBuilder b, Value x, Config c) {
        return b.reshape(x, HloBuilder.dims(x)[0], c.headCount(), c.headDim());
    }
}
