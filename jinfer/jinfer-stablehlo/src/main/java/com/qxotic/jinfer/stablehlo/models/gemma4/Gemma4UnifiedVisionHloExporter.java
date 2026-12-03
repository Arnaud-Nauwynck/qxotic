package com.qxotic.jinfer.stablehlo.models.gemma4;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Linear;
import com.qxotic.jinfer.stablehlo.nn.Norm;
import com.qxotic.jinfer.stablehlo.nn.Quant;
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
 * The Gemma 4 unified vision projector of a {@code gemma4uv} mmproj as its own program (G9),
 * mirroring {@code Gemma4VisionUnified.encode} of {@code jinfer-gemma4}: no transformer, one patch
 * of {@code patch_size · proj_scale_factor} pixels per decoder row.
 *
 * <p>Each {@code vision_N} entry ({@link EntryPoint.Kind#VISION}, {@code N} patches) is stateless:
 *
 * <pre>
 * (weights...,
 *  patches: tensor&lt;N x 3·p² x f32&gt;   im2col rows, [channel][ky][kx], pixels in [−1, 1], raster
 *  coords:  tensor&lt;N x 2 x i32&gt;)     (x, y) patch column and row
 *  -&gt; (rows: tensor&lt;N x modelDim x f32&gt;)
 * </pre>
 *
 * Every step is row-wise, so padding rows only cost compute and are dropped by the caller; there is
 * no {@code count} argument. Host work (sizing, resizing, im2col) is {@link Gemma4VisionInputs}
 * with a merge of 1.
 */
public final class Gemma4UnifiedVisionHloExporter {

    private Gemma4UnifiedVisionHloExporter() {}

    /** The architecture of the program's manifest. */
    public static final String ARCHITECTURE = "gemma4uv";

    static final String PATCH = "v.patch_embd.weight";
    static final String PATCH_BIAS = "v.patch_embd.bias";
    static final String POSITION = "v.position_embd.weight";
    static final String PROJECTION = "mm.input_projection.weight";

    /** {@code Gemma4VisionUnified.LAYER_NORM_EPS}: the three patch layer-norms. */
    static final float LAYER_NORM_EPS = 1e-5f;

    /**
     * Projector geometry: {@code patchSize} is the effective patch side ({@code patch_size ·
     * proj_scale_factor}); {@code positionSize} rows per axis in the position table ({@code [2,
     * positionSize, visionDim]}); {@code rmsEps} the final unweighted RMS norm's epsilon.
     */
    public record Config(
            int patchSize, int visionDim, int modelDim, int positionSize, float rmsEps) {

        public Config {
            if (patchSize <= 0
                    || visionDim <= 0
                    || modelDim <= 0
                    || positionSize <= 0
                    || !(rmsEps > 0f)) {
                throw new IllegalArgumentException("invalid vision geometry");
            }
        }

        /** Elements of one im2col row: {@code 3 · p²}. */
        public int patchVector() {
            return 3 * patchSize * patchSize;
        }

        /**
         * The geometry an mmproj states (same keys and defaults as {@code
         * Gemma4VisionUnified.loadModel}); {@code positionSize} from {@code
         * v.position_embd.weight}'s middle axis.
         */
        public static Config of(GGUF gguf, int positionSize) {
            String type = gguf.getStringOrDefault("clip.vision.projector_type", "");
            if (!ARCHITECTURE.equals(type)) {
                throw new IllegalArgumentException(
                        "vision projector '" + type + "' is not " + ARCHITECTURE);
            }
            int basePatch = gguf.getValueOrDefault(int.class, "clip.vision.patch_size", 16);
            int merge = gguf.getValueOrDefault(int.class, "clip.vision.proj_scale_factor", 3);
            int visionDim = gguf.getValueOrDefault(int.class, "clip.vision.embedding_length", 3840);
            return new Config(
                    Math.multiplyExact(basePatch, Math.max(1, merge)),
                    visionDim,
                    gguf.getValueOrDefault(int.class, "clip.vision.projection_dim", visionDim),
                    positionSize,
                    gguf.getValueOrDefault(
                            float.class, "clip.vision.attention.layer_norm_epsilon", 1e-6f));
        }
    }

    /**
     * {@code patchCounts}: one {@code vision_N} entry per count; {@code weightType}: the storage of
     * the two matrices ({@code F32}, {@code F16} or {@code BF16}); norms, bias and the position
     * table stay f32 as the Java projector reads them.
     */
    public record Options(int[] patchCounts, ElementType weightType) {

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

        /** F32 weights. */
        public Options(int... patchCounts) {
            this(patchCounts, FloatType.F32);
        }

        @Override
        public int[] patchCounts() {
            return patchCounts.clone();
        }

        Quant.Format format(String name) {
            return name.equals(PATCH) || name.equals(PROJECTION)
                    ? Quant.Format.of(weightType)
                    : Quant.Format.F32;
        }
    }

    /** The weight slots, named after the mmproj's tensors. */
    public static List<Slot> weights(Config c, Function<String, Quant.Format> format) {
        int d = c.visionDim(), v = c.patchVector();
        List<Slot> w = new ArrayList<>();
        w.add(LlmProgram.weightSlot(format, "v.patch_norm.1.weight", v));
        w.add(LlmProgram.weightSlot(format, "v.patch_norm.1.bias", v));
        w.add(LlmProgram.weightSlot(format, PATCH, d, v));
        w.add(LlmProgram.weightSlot(format, PATCH_BIAS, d));
        w.add(LlmProgram.weightSlot(format, "v.patch_norm.2.weight", d));
        w.add(LlmProgram.weightSlot(format, "v.patch_norm.2.bias", d));
        w.add(LlmProgram.weightSlot(format, POSITION, 2, c.positionSize(), d));
        w.add(LlmProgram.weightSlot(format, "v.patch_norm.3.weight", d));
        w.add(LlmProgram.weightSlot(format, "v.patch_norm.3.bias", d));
        w.add(LlmProgram.weightSlot(format, PROJECTION, c.modelDim(), d));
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
            HloFunction f = module.function(name);
            Map<String, Value> args = new HashMap<>();
            for (Slot s : weights) {
                args.put(s.name(), f.arg(s.name(), s.type()));
            }
            Value patches = f.arg("patches", TensorType.of(FloatType.F32, n, c.patchVector()));
            Value coords = f.arg("coords", TensorType.of(IntegerType.I32, n, 2));
            HloBuilder b = f.body();
            f.returns(project(b, new WeightValues(b, args, format), c, n, patches, coords));
        }
        return new ExportedModel(
                module.build(), new ProgramManifest(ARCHITECTURE, 0, weights, List.of(), entries));
    }

    /** {@code Gemma4VisionUnified.encode} from the im2col rows on: {@code [n, modelDim]}. */
    static Value project(
            HloBuilder b, WeightValues w, Config c, int n, Value patches, Value coords) {
        int d = c.visionDim();
        Value x =
                Norm.layer(
                        b,
                        patches,
                        w.get("v.patch_norm.1.weight"),
                        w.get("v.patch_norm.1.bias"),
                        LAYER_NORM_EPS);
        x = Linear.apply(b, x, w.get(PATCH), w.get(PATCH_BIAS));
        x =
                Norm.layer(
                        b,
                        x,
                        w.get("v.patch_norm.2.weight"),
                        w.get("v.patch_norm.2.bias"),
                        LAYER_NORM_EPS);

        // separable grid positions: table[x] + table[P + y]
        Value column = b.reshape(b.sliceAxis(coords, 1, 0, 1), n);
        Value row = b.reshape(b.sliceAxis(coords, 1, 1, 2), n);
        Value table = b.reshape(w.get(POSITION), 2L * c.positionSize(), d);
        Value rowIndex = b.add(row, b.splatLike(row, c.positionSize()));
        x = b.add(b.add(x, b.take(table, column)), b.take(table, rowIndex));

        x =
                Norm.layer(
                        b,
                        x,
                        w.get("v.patch_norm.3.weight"),
                        w.get("v.patch_norm.3.bias"),
                        LAYER_NORM_EPS);
        x = Norm.rmsNoWeight(b, x, c.rmsEps());
        return w.linear(PROJECTION, x);
    }
}
