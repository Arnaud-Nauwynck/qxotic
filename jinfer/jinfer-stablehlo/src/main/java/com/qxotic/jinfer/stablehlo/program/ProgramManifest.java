package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.List;

/**
 * What a runtime needs to call an exported model, besides the program: the weight arguments (in
 * order, named after their GGUF tensors), the state arguments (in order; returned updated in the
 * same order after the logits), and the entry functions.
 *
 * <p>Entry functions have the signature {@code (weights..., state..., tokens: tensor<Txi32>, pos:
 * tensor<i32>[, count: tensor<i32>]) -> (logits: tensor<1xVxf32>, state'...)}: they read tokens at
 * positions {@code pos ..} and return the logits of the last one read. Without {@code count} all
 * {@code T} rows are read; a {@link EntryPoint#padded() padded} entry reads only the first {@code
 * count} rows ({@code 1 ≤ count ≤ T}), the others are padding: they change no state and their token
 * ids only need to be valid. Callers keep {@code pos + T ≤ contextCapacity}, also when padded.
 *
 * <p>Two more {@link EntryPoint.Kind kinds} of entries, in programs that offer them: a {@code
 * score_T} entry is a padded prefill returning the logits of all {@code T} rows ({@code [T, V]},
 * the padding rows' undefined); a {@code draft_D} entry {@code (weights..., state..., token:
 * tensor<1xi32>, pos: tensor<i32>) -> (tokens: tensor<Dxi32>, state'...)} drafts {@code D} tokens
 * greedily after {@code token} (the token at {@code pos}, not read by the trunk yet) with the
 * model's own draft head; it changes only the draft head's own state, at positions {@code pos ..
 * pos + D − 1} (callers keep {@code pos + D ≤ contextCapacity}), which the next forward over those
 * positions writes again.
 *
 * <p>An {@code embed_T} entry {@code (weights..., state..., rows: tensor<Txdimxf32>, pos:
 * tensor<i32>, count: tensor<i32>[, coords: tensor<TxPxi32>, advance: tensor<i32>]) -> (logits:
 * tensor<1xVxf32>, state'...)} reads {@code count} rows of encoder output (media) in place of token
 * embeddings, as a padded prefill reads tokens (padding rows: zeros). The model decides how they
 * attend (Qwen3.5: causally, as the Java model). {@code coords} / {@code advance}, for models whose
 * positions media can move ({@code Batch.Positions}): each row's {@code P} coordinates relative to
 * the block's first row, and the number of positions the block advances the model's own position by
 * (Qwen3.5: {@code P = 3}, its M-RoPE delta grows by {@code advance − count}).
 */
public record ProgramManifest(
        String architecture,
        int contextCapacity,
        List<Slot> weights,
        List<Slot> state,
        List<EntryPoint> entryPoints) {

    public ProgramManifest {
        weights = List.copyOf(weights);
        state = List.copyOf(state);
        entryPoints = List.copyOf(entryPoints);
    }

    /** One argument: its name and type. */
    public record Slot(String name, TensorType type) {}

    /**
     * An entry function reading {@code rows} tokens per call, or up to {@code rows} when {@code
     * padded} (it then takes the {@code count} argument); a {@link Kind#DRAFT} entry drafts {@code
     * rows} tokens.
     */
    public record EntryPoint(String function, int rows, boolean padded, Kind kind) {

        /** What an entry returns besides the state: see {@link ProgramManifest}. */
        public enum Kind {
            /** The logits of the last row read, {@code [1, V]}. */
            FORWARD,
            /** The logits of every row, {@code [rows, V]}. */
            SCORE,
            /** {@code rows} drafted token ids, {@code [rows]} i32. */
            DRAFT,
            /** The logits of the last row read, {@code [1, V]}, reading embedding rows. */
            EMBED,
            /**
             * An encoder (a stateless program, e.g. {@code Qwen35VisionHloExporter}): the rows it
             * encodes, {@code [rows / k, width]}, from {@code rows} padded inputs.
             */
            VISION;

            /** The manifest spelling: {@code forward}, {@code score}, {@code draft}. */
            public String key() {
                return name().toLowerCase(java.util.Locale.ROOT);
            }

            /** {@link #key()} back to a kind; {@code null} (absent) is {@link #FORWARD}. */
            public static Kind of(String key) {
                return key == null ? FORWARD : valueOf(key.toUpperCase(java.util.Locale.ROOT));
            }
        }

        public EntryPoint {
            java.util.Objects.requireNonNull(kind, "kind");
        }

        /** A {@link Kind#FORWARD} entry. */
        public EntryPoint(String function, int rows, boolean padded) {
            this(function, rows, padded, Kind.FORWARD);
        }
    }

    /** The entries of {@code kind}, in manifest order. */
    public List<EntryPoint> entries(EntryPoint.Kind kind) {
        return entryPoints.stream().filter(e -> e.kind() == kind).toList();
    }
}
