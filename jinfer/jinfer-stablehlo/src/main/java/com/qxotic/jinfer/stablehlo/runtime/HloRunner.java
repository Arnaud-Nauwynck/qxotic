package com.qxotic.jinfer.stablehlo.runtime;

import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Runs an {@link ExportedModel} on a StableHLO backend: weights bound once, state kept by the
 * runner between calls, one {@link #forward} per batch of tokens.
 *
 * <p>{@link #forward} splits a batch over the entry functions of the {@link ProgramManifest}: each
 * step takes as many tokens as one entry can (a padded {@code prefill_T} reads up to {@code T},
 * {@code decode} one), never crossing the context capacity ({@code pos + T ≤ capacity}, padding
 * included); among the entries taking the most tokens, the smallest wins. {@link #score} splits the
 * same way over the {@code score} entries and returns every row's logits; {@link #draft} calls a
 * {@code draft} entry (speculative decoding, see {@code ProgramManifest}).
 *
 * <p>Sequences: the weights and compiled entries are shared by any number of {@link Sequence}s,
 * each with its own state slots and position. One is active at a time ({@link #use}); the
 * operations below act on it. A runner starts with one active sequence, so a single-context caller
 * never sees them. Switching moves backend handles only (no copy). The public methods are
 * synchronized on the runner: one call at a time, whatever the sequence.
 */
public abstract class HloRunner implements AutoCloseable {

    /**
     * One context: its own state slots (backend handles, held here while the sequence is not
     * active) and position. Closing it frees its state; the active sequence cannot be closed.
     */
    public final class Sequence implements AutoCloseable {
        private Object detached;
        private int position;
        private boolean closed;

        private Sequence(Object detached) {
            this.detached = detached;
        }

        /** The runner this sequence belongs to. */
        public HloRunner runner() {
            return HloRunner.this;
        }

        /** Tokens read so far by this sequence. */
        public int position() {
            synchronized (HloRunner.this) {
                return position;
            }
        }

        @Override
        public void close() {
            synchronized (HloRunner.this) {
                if (closed) {
                    return;
                }
                if (active == this) {
                    throw new IllegalStateException("the active sequence cannot be closed");
                }
                closed = true;
                sequences.remove(this);
                releaseState(detached);
                detached = null;
            }
        }
    }

    /**
     * Weight data in manifest order: dense row-major in the slot's type, allocated in {@code
     * arena}.
     */
    @FunctionalInterface
    public interface WeightSource {
        MemorySegment load(Slot slot, Arena arena);

        /**
         * Called once the backend holds its own copy of {@code data} ({@link #load}'s result for
         * {@code slot}): e.g. to drop the pages of a mapped file. Nothing by default.
         */
        default void bound(Slot slot, MemorySegment data) {}
    }

    protected final ExportedModel model;
    protected final ProgramManifest manifest;
    private final List<Sequence> sequences = new ArrayList<>();
    private Sequence active;
    private boolean closed;

    /**
     * Subclasses call {@link #start()} at the end of their constructor, once they can allocate
     * state.
     */
    protected HloRunner(ExportedModel model) {
        this.model = model;
        this.manifest = model.manifest();
    }

    private double compileSeconds;
    private int compiledEntries, cachedEntries;

    /**
     * Records one compile of the backend (an entry, or the whole program): {@code seconds} spent,
     * {@code cached} when it was read from the cache instead of compiled.
     */
    protected final void compiled(double seconds, boolean cached) {
        compileSeconds += seconds;
        if (cached) {
            cachedEntries++;
        } else {
            compiledEntries++;
        }
    }

    /**
     * Seconds spent compiling the program (or reading compiled code from the cache) when this
     * runner was created: the one-time cost, apart from the calls. 0 for a runner that does not
     * compile (the interpreter).
     */
    public final double compileSeconds() {
        return compileSeconds;
    }

    /** Whether every compiled unit was read from the cache (nothing compiled). */
    public final boolean compileCached() {
        return cachedEntries > 0 && compiledEntries == 0;
    }

    /**
     * {@link #compileSeconds()} for reports: {@code "compile 12.3 s"}, or {@code "compile cached,
     * read in 0.4 s"} when nothing was compiled.
     */
    public final String compileSummary() {
        return String.format(
                java.util.Locale.ROOT,
                "%s %.1f s",
                compileCached() ? "compile cached, read in" : "compile",
                compileSeconds);
    }

    /** Creates the first sequence (zero state) and makes it active. */
    protected final void start() {
        resetState();
        active = new Sequence(null);
        sequences.add(active);
    }

    /** A new sequence with zero state at position 0, not active. */
    public final synchronized Sequence newSequence() {
        open();
        Object current = detachState();
        try {
            resetState();
            Sequence s = new Sequence(detachState());
            sequences.add(s);
            return s;
        } finally {
            attachState(current);
        }
    }

    /** Makes {@code sequence} the active one (a no-op when it already is). */
    public final synchronized void use(Sequence sequence) {
        open();
        if (sequence.runner() != this || sequence.closed) {
            throw new IllegalArgumentException("not an open sequence of this runner");
        }
        if (sequence == active) {
            return;
        }
        active.detached = detachState();
        attachState(sequence.detached);
        sequence.detached = null;
        active = sequence;
    }

    /** The active sequence. */
    public final synchronized Sequence active() {
        return active;
    }

    private void open() {
        if (closed) {
            throw new IllegalStateException("runner is closed");
        }
    }

    public ProgramManifest manifest() {
        return manifest;
    }

    /**
     * What this runner executes on, for reports (the benchmark matrix's {@code backend} object):
     * e.g. the PJRT plugin, its version and attributes. Empty by default.
     */
    public java.util.Map<String, Object> describe() {
        return java.util.Map.of();
    }

    /** Tokens read so far by the active sequence (the position of the next one). */
    public final synchronized int position() {
        return active.position;
    }

    /**
     * Binds every weight: {@code source} is asked for one slot at a time and its arena is closed
     * once the backend holds the data, so at most one host weight is alive (beyond what the backend
     * keeps). Every backend copies the data: it may be released once {@link #bindWeight} returns
     * ({@link WeightSource#bound}).
     */
    public final synchronized void bindWeights(WeightSource source) {
        List<Slot> slots = manifest.weights();
        for (int i = 0; i < slots.size(); i++) {
            Slot s = slots.get(i);
            try (Arena arena = Arena.ofShared()) {
                MemorySegment data = source.load(s, arena);
                if (data.byteSize() != HostData.byteSize(s.type())) {
                    throw new IllegalArgumentException(
                            s.name() + ": " + data.byteSize() + " bytes for " + s.type().mlir());
                }
                bindWeight(i, s, data);
                source.bound(s, data);
            }
        }
    }

    /** Zero state, position 0 (the active sequence). */
    public final synchronized void reset() {
        open();
        resetState();
        active.position = 0;
    }

    /**
     * Reads {@code tokens} at the current position and returns the logits ({@code [vocab]}) of the
     * last one.
     */
    public final synchronized float[] forward(int... tokens) {
        float[][] last = new float[1][];
        read(EntryPoint.Kind.FORWARD, tokens, (out, offset, take) -> last[0] = out);
        return last[0];
    }

    /**
     * Reads {@code tokens} at the current position as {@link #forward} does, through the program's
     * {@code score} entries, and returns the logits of every one ({@code tokens.length} rows of
     * {@code vocab}, row-major). The program must have score entries ({@link #canScore}).
     */
    public final synchronized float[] score(int... tokens) {
        if (!canScore()) {
            throw new UnsupportedOperationException("the program has no score entries");
        }
        int[] vocab = {-1};
        float[][] all = new float[1][];
        read(
                EntryPoint.Kind.SCORE,
                tokens,
                (out, offset, take) -> {
                    if (all[0] == null) {
                        vocab[0] = out.length / take; // trimmed to the real rows
                        all[0] = new float[Math.multiplyExact(tokens.length, vocab[0])];
                    }
                    System.arraycopy(out, 0, all[0], offset * vocab[0], take * vocab[0]);
                });
        return all[0];
    }

    /** Whether the program has {@code score} entries. */
    public boolean canScore() {
        return !manifest.entries(EntryPoint.Kind.SCORE).isEmpty();
    }

    /** The deepest draft the program offers ({@code draft_D} entries), 0 without a draft head. */
    public int maxDraftDepth() {
        return manifest.entries(EntryPoint.Kind.DRAFT).stream()
                .mapToInt(EntryPoint::rows)
                .max()
                .orElse(0);
    }

    /**
     * {@code depth} tokens drafted greedily after {@code token}, the token at the current position
     * (not read yet): the smallest {@code draft_D} entry with {@code D ≥ depth} that fits the
     * context, its first {@code depth} tokens. The position does not move; only the draft head's
     * state at the positions drafted changes (the next {@link #forward} over them writes it again).
     */
    public final synchronized int[] draft(int token, int depth) {
        open();
        int position = active.position;
        if (depth < 1) {
            throw new IllegalArgumentException("draft depth " + depth);
        }
        EntryPoint best = draftEntry(depth, position);
        if (best == null) {
            throw new IllegalStateException(
                    "no draft entry of "
                            + depth
                            + " tokens or more fits at position "
                            + position
                            + " (capacity "
                            + manifest.contextCapacity()
                            + ", depths "
                            + manifest.entries(EntryPoint.Kind.DRAFT).stream()
                                    .map(EntryPoint::rows)
                                    .toList()
                            + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out =
                    invoke(
                            best,
                            List.of(
                                    HostArgument.i32(arena, new int[] {token}, 1),
                                    HostArgument.scalar(arena, position)),
                            arena);
            int[] tokens = out.toArray(java.lang.foreign.ValueLayout.JAVA_INT_UNALIGNED);
            if (tokens.length != best.rows()) {
                throw new IllegalStateException(
                        best.function() + " returned " + tokens.length + " tokens");
            }
            return Arrays.copyOf(tokens, depth);
        }
    }

    @FunctionalInterface
    private interface Chunk {
        /** Output {@code out} of a call reading tokens {@code [offset, offset + take)}. */
        void accept(float[] out, int offset, int take);
    }

    /**
     * Whether {@code tokens} tokens can be read at the current position through the entries of
     * {@code kind} ({@link #forward}: {@code FORWARD}, {@link #score}: {@code SCORE}), without
     * crossing the context capacity.
     */
    public final synchronized boolean canRead(EntryPoint.Kind kind, int tokens) {
        return tokens > 0 && plan(kind, tokens, active.position) != null;
    }

    /**
     * Whether {@link #draft} can draft {@code depth} tokens at the current position: a {@code
     * draft_D} entry with {@code D ≥ depth} fits the context.
     */
    public final synchronized boolean canDraft(int depth) {
        return depth >= 1 && draftEntry(depth, active.position) != null;
    }

    private EntryPoint draftEntry(int depth, int position) {
        EntryPoint best = null;
        for (EntryPoint e : manifest.entries(EntryPoint.Kind.DRAFT)) {
            if (e.rows() >= depth
                    && position + e.rows() <= manifest.contextCapacity()
                    && (best == null || e.rows() < best.rows())) {
                best = e;
            }
        }
        return best;
    }

    /** One call of a split: {@code entry} reading {@code take} tokens. */
    private record Step(EntryPoint entry, int take) {}

    /**
     * How {@code tokens} split over the entries of {@code kind} at {@code position} (see the class
     * comment), or {@code null} when some step finds no entry.
     */
    /** The smallest padded entry of {@code kind} reading all {@code rows} in one call, or null. */
    private List<Step> oneStep(EntryPoint.Kind kind, int rows, int position) {
        EntryPoint best = null;
        for (EntryPoint e : manifest.entries(kind)) {
            if (e.padded()
                    && e.rows() >= rows
                    && position + e.rows() <= manifest.contextCapacity()
                    && (best == null || e.rows() < best.rows())) {
                best = e;
            }
        }
        return best == null ? null : List.of(new Step(best, rows));
    }

    private List<Step> plan(EntryPoint.Kind kind, int tokens, int position) {
        List<EntryPoint> entries = manifest.entries(kind);
        List<Step> steps = new ArrayList<>();
        for (int done = 0; done < tokens; ) {
            int remaining = tokens - done;
            EntryPoint best = null;
            int bestTake = 0;
            for (EntryPoint e : entries) {
                if (position + e.rows() > manifest.contextCapacity()) {
                    continue;
                }
                int take = e.padded() ? Math.min(remaining, e.rows()) : e.rows();
                if (take > remaining) {
                    continue;
                }
                if (take > bestTake || (take == bestTake && e.rows() < best.rows())) {
                    best = e;
                    bestTake = take;
                }
            }
            if (best == null) {
                return null;
            }
            steps.add(new Step(best, bestTake));
            position += bestTake;
            done += bestTake;
        }
        return steps;
    }

    /**
     * Splits {@code tokens} over the entries of {@code kind} (see the class comment) and reads them
     * at the current position, advancing it.
     */
    private void read(EntryPoint.Kind kind, int[] tokens, Chunk sink) {
        open();
        int position = active.position;
        if (tokens.length == 0) {
            throw new IllegalArgumentException("no tokens");
        }
        List<Step> steps = plan(kind, tokens.length, position);
        if (steps == null) {
            throw new IllegalStateException(
                    "no "
                            + kind.key()
                            + " entries read "
                            + tokens.length
                            + " tokens at position "
                            + position
                            + " (capacity "
                            + manifest.contextCapacity()
                            + ")");
        }
        int done = 0;
        for (Step step : steps) {
            EntryPoint best = step.entry();
            int take = step.take();
            int[] chunk = Arrays.copyOfRange(tokens, done, done + best.rows());
            // padding: token 0, any valid id
            Arrays.fill(chunk, take, chunk.length, 0);
            float[] out;
            try (Arena arena = Arena.ofConfined()) {
                List<HostArgument> args = new ArrayList<>();
                args.add(HostArgument.i32(arena, chunk, chunk.length));
                args.add(HostArgument.scalar(arena, position));
                if (best.padded()) {
                    args.add(HostArgument.scalar(arena, take));
                }
                out = HostData.toFloats(FloatType.F32, invoke(best, args, arena));
            }
            if (kind == EntryPoint.Kind.SCORE && best.rows() != take) {
                out = Arrays.copyOf(out, out.length / best.rows() * take);
            }
            position += take;
            active.position = position;
            sink.accept(out, done, take);
            done += take;
        }
    }

    /** Whether the program has {@code embed} entries (media rows, see {@code ProgramManifest}). */
    public boolean canEmbed() {
        return !manifest.entries(EntryPoint.Kind.EMBED).isEmpty();
    }

    /**
     * The width of the rows the {@code embed} entries read ({@code dim}) and the number of
     * coordinates per row they take ({@code P}, 0: no {@code coords} / {@code advance} arguments),
     * from the first entry's signature; {@code null} without embed entries.
     */
    public final int[] embedShape() {
        List<EntryPoint> entries = manifest.entries(EntryPoint.Kind.EMBED);
        if (entries.isEmpty()) {
            return null;
        }
        List<TensorType> args = arguments(entries.get(0).function());
        int first = manifest.weights().size() + manifest.state().size();
        long width = args.get(first).dims()[1];
        int extra = args.size() - first - 3; // [coords, advance][, block]
        int coords = extra >= 2 ? Math.toIntExact(args.get(first + 3).dims()[1]) : 0;
        return new int[] {Math.toIntExact(width), coords};
    }

    /**
     * Whether the {@code embed} entries take the {@code block} flag (their last argument, see
     * {@code LlmProgram}): the program then attends a bidirectional block as one group, which
     * {@link #embed(float[], int, int[], int, boolean)} never splits.
     */
    public final boolean embedBlocks() {
        List<EntryPoint> entries = manifest.entries(EntryPoint.Kind.EMBED);
        if (entries.isEmpty()) {
            return false;
        }
        int first = manifest.weights().size() + manifest.state().size();
        return (arguments(entries.get(0).function()).size() - first - 3) % 2 == 1;
    }

    private List<TensorType> arguments(String function) {
        var type =
                (com.qxotic.jota.stablehlo.type.FunctionType)
                        model.program()
                                .function(function)
                                .orElseThrow(
                                        () -> new IllegalStateException("no function @" + function))
                                .functionType();
        return type.inputs().stream().map(t -> (TensorType) t).toList();
    }

    /**
     * Reads {@code count} embedding rows ({@code rows}: {@code [count, dim]} f32, row-major) at the
     * current position through the program's {@code embed} entries and returns the logits of the
     * last one; the position advances by {@code count}. {@code coords} ({@code [count, P]},
     * row-major, relative to the block's first row, {@code null}: row {@code r} has every
     * coordinate {@code r}) and {@code advance} (the positions the block moves the model's own
     * position by, e.g. Qwen3.5's M-RoPE delta; {@code count} when {@code coords} is null) are
     * passed to programs whose embed entries take them ({@link #embedShape}). A block longer than
     * the largest entry is split as {@code Batch.Positions.slice} splits it: coordinates rebased to
     * each chunk, every chunk but the last advancing by its own length.
     */
    public final synchronized float[] embed(float[] rows, int count, int[] coords, int advance) {
        return embed(rows, count, coords, advance, false);
    }

    /**
     * {@link #embed(float[], int, int[], int)} for rows that are, when {@code bidirectional}, one
     * bidirectional attention group ({@code Batch.Input.Embeddings.bidirectional}): in a program
     * whose embed entries take the {@code block} flag ({@link #embedBlocks}) they are read in one
     * call, by the smallest entry that holds them (an {@link IllegalStateException} when none
     * does); a program without the flag attends them as it was exported to (Qwen3.5: causally, as
     * its Java model) and may split them.
     */
    public final synchronized float[] embed(
            float[] rows, int count, int[] coords, int advance, boolean bidirectional) {
        open();
        int[] shape = embedShape();
        if (shape == null) {
            throw new UnsupportedOperationException("the program has no embed entries");
        }
        int width = shape[0], dims = shape[1];
        if (count < 1 || rows.length != Math.multiplyExact(count, width)) {
            throw new IllegalArgumentException(
                    rows.length + " floats for " + count + " rows of " + width);
        }
        if (coords == null) {
            coords = new int[count * Math.max(dims, 1)];
            for (int r = 0; r < count; r++) {
                Arrays.fill(coords, r * Math.max(dims, 1), (r + 1) * Math.max(dims, 1), r);
            }
            advance = count;
        } else if (dims == 0) {
            throw new IllegalArgumentException("the program's embed entries take no coordinates");
        } else if (coords.length != count * dims) {
            throw new IllegalArgumentException(
                    coords.length + " coordinates for " + count + " rows of " + dims);
        }
        int position = active.position;
        boolean blocks = embedBlocks();
        List<Step> steps =
                blocks && bidirectional
                        ? oneStep(EntryPoint.Kind.EMBED, count, position)
                        : plan(EntryPoint.Kind.EMBED, count, position);
        if (steps == null) {
            throw new IllegalStateException(
                    "no embed entries read "
                            + (blocks && bidirectional ? "a bidirectional block of " : "")
                            + count
                            + " rows at position "
                            + position
                            + " (capacity "
                            + manifest.contextCapacity()
                            + ")");
        }
        float[] last = null;
        int done = 0;
        for (Step step : steps) {
            EntryPoint e = step.entry();
            int take = step.take();
            boolean final_ = done + take == count;
            float[] chunk = new float[e.rows() * width]; // padding rows: zeros
            System.arraycopy(rows, done * width, chunk, 0, take * width);
            try (Arena arena = Arena.ofConfined()) {
                List<HostArgument> args = new ArrayList<>();
                args.add(
                        new HostArgument(
                                TensorType.of(FloatType.F32, e.rows(), width),
                                HostData.fromFloats(arena, FloatType.F32, chunk)));
                args.add(HostArgument.scalar(arena, position));
                args.add(HostArgument.scalar(arena, take));
                if (dims > 0) {
                    int[] c = new int[e.rows() * dims]; // padding rows: 0
                    for (int i = 0; i < take * dims; i++) {
                        c[i] = coords[done * dims + i] - done;
                    }
                    args.add(HostArgument.i32(arena, c, e.rows(), dims));
                    args.add(HostArgument.scalar(arena, final_ ? advance - done : take));
                }
                if (blocks) {
                    args.add(HostArgument.scalar(arena, bidirectional ? 1 : 0));
                }
                last = HostData.toFloats(FloatType.F32, invoke(e, args, arena));
            }
            position += take;
            active.position = position;
            done += take;
        }
        return last;
    }

    /**
     * The smallest {@code vision} entry reading {@code inputs} rows or more (see {@code
     * ProgramManifest}), or {@code null} when none does.
     */
    public final EntryPoint visionEntry(int inputs) {
        EntryPoint best = null;
        for (EntryPoint e : manifest.entries(EntryPoint.Kind.VISION)) {
            if (e.rows() >= inputs && (best == null || e.rows() < best.rows())) {
                best = e;
            }
        }
        return best;
    }

    /**
     * Calls the {@code vision} entry {@code entry} of a stateless program with {@code inputs} (its
     * arguments after the weights) and returns its result as f32.
     */
    public final synchronized float[] encode(EntryPoint entry, List<HostArgument> inputs) {
        open();
        if (entry.kind() != EntryPoint.Kind.VISION || !manifest.entryPoints().contains(entry)) {
            throw new IllegalArgumentException("not a vision entry of this program: " + entry);
        }
        if (!manifest.state().isEmpty()) {
            throw new IllegalStateException("vision entries are for stateless programs");
        }
        try (Arena arena = Arena.ofConfined()) {
            return HostData.toFloats(FloatType.F32, invoke(entry, inputs, arena));
        }
    }

    /**
     * Moves the cursor to {@code position} without touching the state: after a checkpoint restore
     * ({@code ContextState.resumeAt} of the Java models).
     */
    public final synchronized void resumeAt(int position) {
        if (position < 0 || position > manifest.contextCapacity()) {
            throw new IllegalArgumentException(
                    "position " + position + " outside 0.." + manifest.contextCapacity());
        }
        active.position = position;
    }

    /**
     * The bytes of state slot {@code index} (its type, dense row-major), copied into {@code arena}.
     */
    public final synchronized MemorySegment readState(int index, Arena arena) {
        MemorySegment data = stateBytes(index, arena);
        long expected = HostData.byteSize(manifest.state().get(index).type());
        if (data.byteSize() != expected) {
            throw new IllegalStateException(
                    "state " + index + ": " + data.byteSize() + " bytes, expected " + expected);
        }
        return data;
    }

    /** Replaces state slot {@code index} with {@code data} (its type, dense row-major). */
    public final synchronized void writeState(int index, MemorySegment data) {
        Slot s = manifest.state().get(index);
        if (data.byteSize() != HostData.byteSize(s.type())) {
            throw new IllegalArgumentException(
                    s.name() + ": " + data.byteSize() + " bytes for " + s.type().mlir());
        }
        setState(index, s, data);
    }

    /** The state tensors, in manifest order, widened to f32 (for tests and checkpoints). */
    public abstract List<float[]> state();

    protected abstract MemorySegment stateBytes(int index, Arena arena);

    /** {@code data} is the caller's: copy it. */
    protected abstract void setState(int index, Slot slot, MemorySegment data);

    protected abstract void bindWeight(int index, Slot slot, MemorySegment data);

    /** Replaces the active state with zero state (the previous one is freed). */
    protected abstract void resetState();

    /**
     * Takes the active state's handles out of the backend (it holds none until {@link #attachState}
     * or {@link #resetState}); the result is opaque to this class.
     */
    protected abstract Object detachState();

    /** Installs handles taken by {@link #detachState} as the active state. */
    protected abstract void attachState(Object state);

    /** Frees handles taken by {@link #detachState}. */
    protected abstract void releaseState(Object state);

    /**
     * Calls {@code entry} with the weights, the active state and {@code inputs} (the entry's other
     * arguments, in order: see {@code ProgramManifest}), advancing the state; returns its first
     * result's bytes (logits as f32, drafted tokens as i32; dense row-major), allocated in {@code
     * arena}.
     */
    protected abstract MemorySegment invoke(
            EntryPoint entry, List<HostArgument> inputs, Arena arena);

    /** Frees the inactive sequences' state, then the backend ({@link #closeBackend}). */
    @Override
    public final synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        for (Sequence s : sequences) {
            if (s != active) {
                releaseState(s.detached);
                s.detached = null;
            }
            s.closed = true;
        }
        sequences.clear();
        closeBackend();
    }

    /** Frees the weights, the active state and the backend's own resources. */
    protected abstract void closeBackend();
}
