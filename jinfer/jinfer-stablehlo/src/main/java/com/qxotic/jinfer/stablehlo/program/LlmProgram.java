package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * The calling contract every exported language model follows, so that one runner ({@code
 * HloRunner}) drives any of them:
 *
 * <pre>
 * {@code @decode}     (weights…, state…, tokens: tensor<1xi32>, pos: tensor<i32>)               → (logits [1, V], state'…)
 * {@code @prefill_N}  (weights…, state…, tokens: tensor<Nxi32>, pos: tensor<i32>, count: tensor<i32>) → (logits of row count−1, state'…)
 * {@code @score_N}    (same arguments as prefill_N)                                              → (logits [N, V], state'…)
 * {@code @draft_D}    (weights…, state…, tokens: tensor<1xi32>, pos: tensor<i32>)               → (tokens [D] i32, state'…)
 * {@code @embed_N}    (weights…, state…, rows: tensor<Nxdimxf32>, pos, count[, coords: tensor<NxPxi32>, advance][, block: tensor<i32>]) → (logits [1, V], state'…)
 * </pre>
 *
 * The score, draft and embed entries are optional ({@link Entries}): a score entry is a prefill
 * whose {@link Entry#lastRow} keeps every row; a draft entry runs the model's {@link Draft} body;
 * an embed entry runs the {@link Body} with {@link Entry#embeddings} in place of {@link
 * Entry#tokens}; with {@link Entries#embedBlocks} its last argument {@code block} (0 or 1) says
 * whether the rows are one bidirectional attention group ({@code Batch.Input.Embeddings
 * .bidirectional}).
 *
 * <p>Every state argument is aliased to its result ({@code tf.aliasing_output}, donated by PJRT). A
 * model exporter supplies its weight and state slots and a {@link Body} that computes the logits
 * from an {@link Entry}, replacing in {@link Entry#state} each state value it updates.
 */
public final class LlmProgram {

    private LlmProgram() {}

    /**
     * What a body gets for one entry function: the builder, the weights, the state values by slot
     * name (to be replaced by their updated values), the token ids {@code [rows]}, the start
     * position (rank-0 i32) and, for a padded prefill, the number of real rows (rank-0 i32, else
     * {@code null}). In an embed entry {@code tokens} is {@code null} and {@code embeddings} holds
     * the rows ({@code [rows, dim]} f32), with {@code coords} ({@code [rows, P]} i32) and {@code
     * advance} (rank-0 i32) when the program takes coordinates ({@link Entries#embedCoords}), and
     * {@code block} (rank-0 i32, 0 or 1) when it takes the bidirectional flag ({@link
     * Entries#embedBlocks}).
     */
    public record Entry(
            HloBuilder b,
            WeightValues weights,
            Map<String, Value> state,
            Value tokens,
            Value pos,
            Value count,
            int rows,
            boolean allRows,
            Value embeddings,
            Value coords,
            Value advance,
            Value block) {

        /** A token entry. */
        public Entry(
                HloBuilder b,
                WeightValues weights,
                Map<String, Value> state,
                Value tokens,
                Value pos,
                Value count,
                int rows,
                boolean allRows) {
            this(b, weights, state, tokens, pos, count, rows, allRows, null, null, null, null);
        }

        /**
         * Whether the rows are one bidirectional group (rank-0 {@code i1}, for {@code
         * Attention.gqa}'s {@code block}); {@code null} when the entry takes no such flag.
         */
        public Value bidirectional() {
            return block == null
                    ? null
                    : b.compare(HloBuilder.Cmp.NE, block, b.scalar(IntegerType.I32, 0));
        }

        /** Whether this entry reads embedding rows. */
        public boolean embedding() {
            return embeddings != null;
        }

        /** {@code pos + i} for each row, {@code [rows]} i32. */
        public Value positions() {
            return b.add(
                    b.iota(IntegerType.I32, 0, rows), b.broadcastInDim(pos, new long[0], rows));
        }

        /**
         * The last real row of {@code x} ({@code [rows, d]}): row {@code count − 1}, {@code [1,
         * d]}; in a score entry, {@code x} itself (every row).
         */
        public Value lastRow(Value x) {
            if (allRows) {
                return x;
            }
            return lastRealRow(x);
        }

        /** Row {@code count − 1} of {@code x} ({@code [rows, d]}), in every kind of entry. */
        public Value lastRealRow(Value x) {
            long d = HloBuilder.dims(x)[1];
            return count == null
                    ? b.sliceAxis(x, 0, rows - 1, rows)
                    : b.dynamicSlice(
                            x, List.of(b.addScalar(count, -1), b.scalar(IntegerType.I32, 0)), 1, d);
        }
    }

    /**
     * One entry function's computation: returns the logits {@code [1, V]} (f32), or {@code [rows,
     * V]} in a score entry (through {@link Entry#lastRow}); a draft entry's {@link Draft} returns
     * token ids instead.
     */
    @FunctionalInterface
    public interface Body {
        Value logits(Entry entry);
    }

    /**
     * A draft entry's computation: {@code depth} token ids ({@code [depth]} i32) drafted after the
     * {@link Entry#tokens} ({@code [1]}) at {@link Entry#pos}, replacing in {@link Entry#state}
     * each state value it updates.
     */
    @FunctionalInterface
    public interface Draft {
        Value tokens(Entry entry, int depth);
    }

    /**
     * The entry functions of a program: {@code decode} / padded {@code prefill_N} per {@code
     * rowCounts}, padded {@code score_N} per {@code scoreRows}, {@code draft_D} per {@code
     * draftDepths} (needs a {@link Draft}), padded {@code embed_N} per {@code embedRows}, reading
     * rows of {@code embedWidth} with {@code embedCoords} coordinates each (0: no {@code coords} /
     * {@code advance} arguments), and a {@code block} flag argument when {@code embedBlocks}.
     */
    public record Entries(
            int[] rowCounts,
            int[] scoreRows,
            int[] draftDepths,
            int[] embedRows,
            int embedWidth,
            int embedCoords,
            boolean embedBlocks) {
        public Entries {
            rowCounts = rowCounts.clone();
            scoreRows = scoreRows.clone();
            draftDepths = draftDepths.clone();
            embedRows = embedRows.clone();
            if (embedRows.length > 0 && embedWidth < 1) {
                throw new IllegalArgumentException("embed entries without a row width");
            }
        }

        /** Embed entries without a {@code block} flag. */
        public Entries(
                int[] rowCounts,
                int[] scoreRows,
                int[] draftDepths,
                int[] embedRows,
                int embedWidth,
                int embedCoords) {
            this(rowCounts, scoreRows, draftDepths, embedRows, embedWidth, embedCoords, false);
        }

        /** Without embed entries. */
        public Entries(int[] rowCounts, int[] scoreRows, int[] draftDepths) {
            this(rowCounts, scoreRows, draftDepths, new int[0], 0, 0, false);
        }

        /** Forward entries only. */
        public static Entries of(int... rowCounts) {
            return new Entries(rowCounts, new int[0], new int[0]);
        }
    }

    /** The weight slot {@code name} of logical {@code dims} in its storage format. */
    public static Slot weightSlot(
            Function<String, Quant.Format> format, String name, long... dims) {
        return new Slot(name, Quant.storage(format.apply(name), dims));
    }

    /**
     * The program (module {@code architecture}, other characters than {@code [A-Za-z0-9_]} replaced
     * by {@code _}: IREE cannot resolve {@code gpt-oss.decode}) with {@code @decode} for a row
     * count of 1 and a padded {@code @prefill_N} for each other count, and its manifest.
     */
    public static ExportedModel export(
            String architecture,
            int contextCapacity,
            int[] rowCounts,
            List<Slot> weights,
            List<Slot> state,
            Function<String, Quant.Format> format,
            Body body) {
        return export(
                architecture,
                contextCapacity,
                Entries.of(rowCounts),
                weights,
                state,
                format,
                body,
                null);
    }

    /** {@link #export} with score and draft entries ({@code draft} null without draft depths). */
    public static ExportedModel export(
            String architecture,
            int contextCapacity,
            Entries spec,
            List<Slot> weights,
            List<Slot> state,
            Function<String, Quant.Format> format,
            Body body,
            Draft draft) {
        HloModule module = new HloModule(architecture.replaceAll("[^A-Za-z0-9_]", "_"));
        List<EntryPoint> entries = new ArrayList<>();
        for (int rows : spec.rowCounts()) {
            boolean padded = rows > 1;
            String name = padded ? "prefill_" + rows : "decode";
            entries.add(new EntryPoint(name, rows, padded));
            function(module.function(name), weights, state, format, rows, padded, false, body);
        }
        for (int rows : spec.embedRows()) {
            String name = "embed_" + rows;
            entries.add(new EntryPoint(name, rows, true, EntryPoint.Kind.EMBED));
            embedFunction(module.function(name), weights, state, format, rows, spec, body);
        }
        for (int rows : spec.scoreRows()) {
            String name = "score_" + rows;
            entries.add(new EntryPoint(name, rows, true, EntryPoint.Kind.SCORE));
            function(module.function(name), weights, state, format, rows, true, true, body);
        }
        for (int depth : spec.draftDepths()) {
            if (draft == null || depth < 1) {
                throw new IllegalArgumentException("draft depth " + depth + " without a draft");
            }
            String name = "draft_" + depth;
            entries.add(new EntryPoint(name, depth, false, EntryPoint.Kind.DRAFT));
            function(
                    module.function(name),
                    weights,
                    state,
                    format,
                    1,
                    false,
                    false,
                    e -> draft.tokens(e, depth));
        }
        return new ExportedModel(
                module.build(),
                new ProgramManifest(architecture, contextCapacity, weights, state, entries));
    }

    private static Map<String, Value> stateArgs(HloFunction f, List<Slot> stateSlots) {
        Map<String, Value> state = new LinkedHashMap<>();
        for (int i = 0; i < stateSlots.size(); i++) {
            Slot s = stateSlots.get(i);
            state.put(s.name(), f.arg(s.name(), s.type(), List.of(HloFunction.aliasOutput(1 + i))));
        }
        return state;
    }

    private static void embedFunction(
            HloFunction f,
            List<Slot> weightSlots,
            List<Slot> stateSlots,
            Function<String, Quant.Format> format,
            int rows,
            Entries spec,
            Body body) {
        Map<String, Value> args = new HashMap<>();
        for (Slot s : weightSlots) {
            args.put(s.name(), f.arg(s.name(), s.type()));
        }
        Map<String, Value> state = stateArgs(f, stateSlots);
        Value embeddings =
                f.arg(
                        "rows",
                        TensorType.of(
                                com.qxotic.jota.stablehlo.type.FloatType.F32,
                                rows,
                                spec.embedWidth()));
        Value pos = f.arg("pos", TensorType.of(IntegerType.I32));
        Value count = f.arg("count", TensorType.of(IntegerType.I32));
        Value coords = null, advance = null;
        if (spec.embedCoords() > 0) {
            coords = f.arg("coords", TensorType.of(IntegerType.I32, rows, spec.embedCoords()));
            advance = f.arg("advance", TensorType.of(IntegerType.I32));
        }
        Value block = spec.embedBlocks() ? f.arg("block", TensorType.of(IntegerType.I32)) : null;
        HloBuilder b = f.body();
        Entry entry =
                new Entry(
                        b,
                        new WeightValues(b, args, format),
                        state,
                        null,
                        pos,
                        count,
                        rows,
                        false,
                        embeddings,
                        coords,
                        advance,
                        block);
        Value logits = body.logits(entry);
        List<Value> results = new ArrayList<>();
        results.add(logits);
        for (Slot s : stateSlots) {
            results.add(state.get(s.name()));
        }
        f.returns(results);
    }

    private static void function(
            HloFunction f,
            List<Slot> weightSlots,
            List<Slot> stateSlots,
            Function<String, Quant.Format> format,
            int rows,
            boolean padded,
            boolean allRows,
            Body body) {
        Map<String, Value> args = new HashMap<>();
        for (Slot s : weightSlots) {
            args.put(s.name(), f.arg(s.name(), s.type()));
        }
        Map<String, Value> state = stateArgs(f, stateSlots);
        Value tokens = f.arg("tokens", TensorType.of(IntegerType.I32, rows));
        Value pos = f.arg("pos", TensorType.of(IntegerType.I32));
        Value count = padded ? f.arg("count", TensorType.of(IntegerType.I32)) : null;
        HloBuilder b = f.body();
        Entry entry =
                new Entry(
                        b,
                        new WeightValues(b, args, format),
                        state,
                        tokens,
                        pos,
                        count,
                        rows,
                        allRows);
        Value logits = body.logits(entry);
        List<Value> results = new ArrayList<>();
        results.add(logits);
        for (Slot s : stateSlots) {
            results.add(state.get(s.name()));
        }
        f.returns(results);
    }
}
