package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.StateCheckpoints;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * A jinfer {@link LanguageModel} computed by an exported StableHLO program ({@link HloRunner}: XLA,
 * IREE or the interpreter), so the chat engine, the server and the samplers run it unchanged.
 *
 * <p>One runner holds the weights and compiled entries; every {@link State} is one {@link
 * HloRunner.Sequence} of it (own state slots and position). Calls on different states are
 * serialized on the runner.
 *
 * <p>Inputs: token batches. {@link Batch.Outputs#LAST} reads the batch through the program's
 * entries (prefill buckets, then decode); {@link Batch.Outputs#ALL} reads it through its {@code
 * score} entries (logits of every row) when it has them, else one token at a time. Embedding rows
 * (media, {@link Batch.Input.Embeddings}) go through the program's {@code embed} entries, with
 * their positions when the program takes coordinates (Qwen3.5's M-RoPE); refused by a program
 * without them. Packed sequences are refused.
 *
 * <p>Speculative decoding ({@link SpeculativeDecoding}): ready when the program has {@code draft}
 * and {@code score} entries (Qwen3.5 with its MTP layer) and a checkpoint layout (to roll back a
 * rejected draft); see {@link HloSpeculative}.
 *
 * <p>Context: the program has a static capacity ({@link
 * com.qxotic.jinfer.stablehlo.program.ProgramManifest#contextCapacity()}); a state asked for more
 * is refused (export with a larger context: {@code jinfer.hlo.context}).
 *
 * <p>Checkpoints: with a {@link StateCheckpoints} layout ({@link HloExports#checkpoints}), {@link
 * #checkpointCodec()} reads and writes the state's sequence in the Java model's codec layout, so
 * the prompt cache restores prefixes instead of recomputing them, and a checkpoint taken from the
 * Java model restores here (and back).
 */
public final class HloLanguageModel<C extends ContextConfiguration>
        implements LanguageModel<C, ExportedModel, HloLanguageModel.State>,
                SpeculativeDecoding<HloLanguageModel.State>,
                Multimodal {

    private static final Cleaner CLEANER = Cleaner.create();

    private final C configuration;
    private final ExportedModel exported;
    private final HloRunner runner;
    private final int vocabulary;
    private final Optional<CheckpointCodec<State>> codec;
    private final Multimodal media;
    private final List<WeakReference<State>> states = new ArrayList<>();

    /** How the load went (backend, settings, timings); set by {@link HloModelProvider}. */
    private volatile Map<String, Object> backendDescription = Map.of("route", "hlo");

    /**
     * {@code runner} runs {@code exported} with its weights bound; this model uses its sequences
     * and does not close it.
     */
    public HloLanguageModel(C configuration, ExportedModel exported, HloRunner runner) {
        this(configuration, exported, runner, null);
    }

    /**
     * As above, with the program's checkpoint layout {@code checkpoints} (null: no codec, prompt
     * caches recompute).
     */
    public HloLanguageModel(
            C configuration,
            ExportedModel exported,
            HloRunner runner,
            StateCheckpoints checkpoints) {
        this(configuration, exported, runner, checkpoints, null);
    }

    /**
     * As above, with {@code media}: the projectors (vision / audio encoders, run by the Java model)
     * whose rows the program's {@code embed} entries read; {@code null}, or a program without embed
     * entries: no media.
     */
    public HloLanguageModel(
            C configuration,
            ExportedModel exported,
            HloRunner runner,
            StateCheckpoints checkpoints,
            Multimodal media) {
        this.media = runner.canEmbed() ? media : null;
        this.configuration = configuration;
        this.exported = exported;
        this.runner = runner;
        this.vocabulary = configuration.vocabularySize();
        this.codec = Optional.ofNullable(checkpoints).map(Codec::new);
    }

    /**
     * The Java model's projector for {@code modality} (it encodes on the CPU; the program reads its
     * rows), when the program has {@code embed} entries; else empty.
     */
    @Override
    public <R extends Media> Optional<MediaProjector<R>> projector(Class<R> modality) {
        return media == null ? Optional.empty() : media.projector(modality);
    }

    @Override
    public boolean supports(Class<? extends Media> modality) {
        return media != null && media.supports(modality);
    }

    @Override
    public Optional<CheckpointCodec<State>> checkpointCodec() {
        return codec;
    }

    /** {@link StateCheckpoints} on the state's sequence; the base class checks span and size. */
    private final class Codec extends CheckpointCodec<State> {
        private final StateCheckpoints layout;

        Codec(StateCheckpoints layout) {
            this.layout = layout;
        }

        @Override
        protected long sizeOf(int positions) {
            return layout.byteSize(runner, positions);
        }

        @Override
        protected void transfer(
                State state, int from, int to, MemorySegment memory, boolean capture) {
            synchronized (runner) {
                runner.use(state.sequence);
                if (capture) {
                    runner.resumeAt(to); // the state's position; ingest repositions anyway
                    layout.capture(runner, from, to, memory);
                } else {
                    layout.restore(runner, from, to, memory);
                }
            }
            Reference.reachabilityFence(HloLanguageModel.this);
        }
    }

    @Override
    public C configuration() {
        return configuration;
    }

    /** The program and its manifest. */
    @Override
    public ExportedModel weights() {
        return exported;
    }

    public HloRunner runner() {
        return runner;
    }

    /**
     * What computes this model and what loading it cost, for benchmark reports: {@code route}
     * ({@code hlo}), {@code backend} ({@code xla}, {@code iree} or {@code interpreter}), {@code
     * weights}, {@code context}, {@code prefill} (entry row counts), {@code package} ({@code
     * exported} or {@code read}), and {@code export_ms}, {@code compile_ms}, {@code bind_ms}.
     * JinferBench reads it by name, without depending on this module.
     */
    public Map<String, Object> backendDescription() {
        return backendDescription;
    }

    void backendDescription(Map<String, Object> description) {
        this.backendDescription =
                java.util.Collections.unmodifiableMap(new java.util.LinkedHashMap<>(description));
    }

    /**
     * The arena the runner closes with, held so it stays reachable as long as this model is. Once
     * the weights are bound nothing else here refers to it, and an {@code Arena.ofAuto()} load
     * arena that turns unreachable runs its cleanup - closing the runner under a live model.
     */
    @SuppressWarnings({"unused", "FieldCanBeLocal"})
    private volatile Object lifetime;

    void keepAlive(Object arena) {
        this.lifetime = arena;
    }

    @Override
    public State newState(int contextCapacity, int batchCapacity) {
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            return create(contextCapacity, batchCapacity, arena, true);
        } catch (RuntimeException | Error failure) {
            Arenas.close(arena);
            throw failure;
        }
    }

    @Override
    public State newState(
            int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
        return create(contextCapacity, batchCapacity, arena, false);
    }

    private State create(
            int contextCapacity,
            int batchCapacity,
            MemoryArena<MemorySegment> arena,
            boolean ownsArena) {
        int max = exported.manifest().contextCapacity();
        if (contextCapacity > max) {
            throw new IllegalArgumentException(
                    "context capacity "
                            + contextCapacity
                            + " beyond the exported program's "
                            + max
                            + " (export with a larger context: jinfer.hlo.context)");
        }
        HloRunner.Sequence sequence;
        synchronized (this) {
            releaseClosedStates();
            sequence = runner.newSequence();
        }
        State state;
        try {
            state =
                    new State(
                            contextCapacity, batchCapacity, arena, ownsArena, sequence, vocabulary);
        } catch (RuntimeException | Error failure) {
            sequence.close();
            throw failure;
        }
        synchronized (this) {
            states.add(new WeakReference<>(state));
        }
        CLEANER.register(state, new Release(sequence));
        return state;
    }

    /**
     * Closed states keep their sequence until collected (state close cannot be hooked): free those
     * eagerly when a new one is made.
     */
    private void releaseClosedStates() {
        for (Iterator<WeakReference<State>> it = states.iterator(); it.hasNext(); ) {
            State s = it.next().get();
            if (s == null) {
                it.remove();
            } else if (!s.isAlive()) {
                closeSequence(s.sequence);
                it.remove();
            }
        }
    }

    private static void closeSequence(HloRunner.Sequence sequence) {
        try {
            sequence.close();
        } catch (IllegalStateException ignored) {
            // the runner is closed: nothing left to free
        }
    }

    /** Cleaner action: must not reference the state. */
    private record Release(HloRunner.Sequence sequence) implements Runnable {
        @Override
        public void run() {
            closeSequence(sequence);
        }
    }

    @Override
    public void ingest(State state, Batch batch) {
        state.exclusively(
                () -> {
                    if (batch.input() instanceof Batch.Input.Embeddings media) {
                        ingestMedia(state, media);
                        return;
                    }
                    if (!(batch.input() instanceof Batch.Input.Tokens tokens)) {
                        throw new UnsupportedOperationException(
                                "exported StableHLO programs read token and embedding batches,"
                                        + " not "
                                        + batch.input().getClass().getSimpleName());
                    }
                    int[] ids = tokens.ids();
                    if (ids.length == 0) {
                        throw new IllegalArgumentException("empty batch");
                    }
                    if (ids.length > state.batchCapacity()) {
                        throw new IllegalArgumentException(
                                "batch size "
                                        + ids.length
                                        + " outside 1.."
                                        + state.batchCapacity());
                    }
                    if (state.position() + ids.length > state.contextCapacity()) {
                        throw new IllegalArgumentException(
                                "batch ends at "
                                        + (state.position() + ids.length)
                                        + " beyond context capacity "
                                        + state.contextCapacity());
                    }
                    for (int id : ids) {
                        if (id < 0 || id >= vocabulary) {
                            throw new IllegalArgumentException(
                                    "token " + id + " out of vocabulary");
                        }
                    }
                    float[][] rows;
                    synchronized (runner) {
                        runner.use(state.sequence);
                        runner.resumeAt(state.position());
                        if (batch.outputs() == Batch.Outputs.ALL
                                && runner.canRead(EntryPoint.Kind.SCORE, ids.length)) {
                            float[] all = runner.score(ids);
                            rows = new float[ids.length][];
                            for (int i = 0; i < ids.length; i++) {
                                rows[i] =
                                        Arrays.copyOfRange(
                                                all, i * vocabulary, (i + 1) * vocabulary);
                            }
                        } else if (batch.outputs() == Batch.Outputs.ALL) {
                            rows = new float[ids.length][];
                            for (int i = 0; i < ids.length; i++) {
                                rows[i] = runner.forward(ids[i]);
                            }
                        } else {
                            rows = new float[][] {runner.forward(ids)};
                        }
                    }
                    state.outputs = rows;
                    state.advance(ids.length, batch.outputs());
                });
        Reference.reachabilityFence(this);
    }

    /**
     * Media rows through the program's {@code embed} entries: the logits of the last row are
     * retained. How the rows attend is the program's: Gemma 4 reads a {@code bidirectional} block
     * as one group in one call (as its Java model), Qwen3.5 causally whatever the flag says (as its
     * Java model).
     */
    private void ingestMedia(State state, Batch.Input.Embeddings media) {
        int[] shape = runner.embedShape();
        if (shape == null) {
            throw new UnsupportedOperationException(
                    "the exported program reads no media rows (export with jinfer.hlo.media)");
        }
        int count = media.count();
        long width = media.rows().shape().flatAt(1);
        if (width != shape[0]) {
            throw new IllegalArgumentException(
                    "embedding width " + width + " != model width " + shape[0]);
        }
        if (state.position() + count > state.contextCapacity()) {
            throw new IllegalArgumentException(
                    "batch ends at "
                            + (state.position() + count)
                            + " beyond context capacity "
                            + state.contextCapacity());
        }
        int[] coords = null;
        int advance = count;
        Batch.Positions positions = media.positions();
        if (positions != null) {
            if (positions.dimensions() != shape[1]) {
                throw new IllegalArgumentException(
                        "media positions of "
                                + positions.dimensions()
                                + " coordinates; the program takes "
                                + shape[1]);
            }
            coords = new int[count * shape[1]];
            for (int r = 0; r < count; r++) {
                for (int d = 0; d < shape[1]; d++) {
                    coords[r * shape[1] + d] = positions.value(r, d);
                }
            }
            advance = positions.advance();
        }
        float[] rows =
                Views.toFloatArray(
                        Views.castToSegmentBacked(media.rows(), "embedding rows"), "rows");
        float[] last;
        synchronized (runner) {
            runner.use(state.sequence);
            runner.resumeAt(state.position());
            last = runner.embed(rows, count, coords, advance, media.bidirectional());
        }
        state.outputs = new float[][] {last};
        state.advance(count, Batch.Outputs.LAST);
    }

    @Override
    public MemoryView<?> logits(State state, int output) {
        MemoryView<?> result =
                state.exclusively(
                        () -> {
                            if (output < 0 || output >= state.outputCount()) {
                                throw new IndexOutOfBoundsException(
                                        "output "
                                                + output
                                                + " outside 0.."
                                                + (state.outputCount() - 1));
                            }
                            float[] row = state.outputs[output];
                            Views.copyFromArray(state.logits, 0, row, 0, row.length, "logits");
                            return state.logits;
                        });
        Reference.reachabilityFence(this);
        return result;
    }

    /**
     * Ready when the program drafts ({@code draft} entries), verifies ({@code score} entries) and
     * the model has a checkpoint codec (rollback of a rejected draft).
     */
    @Override
    public boolean speculationReady() {
        return runner.maxDraftDepth() > 0 && runner.canScore() && codec.isPresent();
    }

    @Override
    public SpeculationResult speculate(
            State state,
            Sampler sampler,
            Constraints constraints,
            int depth,
            GenerationListener listener,
            SpeculationAudit audit) {
        long timeoutNanos = constraints.timeout().isZero() ? 0 : constraints.timeout().toNanos();
        SpeculationResult result =
                state.exclusively(
                        () -> {
                            int remaining = state.contextCapacity() - state.position();
                            int budget =
                                    constraints.maxOutputTokens() == Constraints.UNLIMITED
                                            ? remaining
                                            : Math.min(constraints.maxOutputTokens(), remaining);
                            return HloSpeculative.generate(
                                    this,
                                    state,
                                    budget,
                                    timeoutNanos,
                                    constraints.stopTokens(),
                                    depth,
                                    sampler,
                                    listener,
                                    audit);
                        });
        Reference.reachabilityFence(this);
        return result;
    }

    /**
     * Whether {@code drafts} tokens can be drafted and then verified with the seed ({@code drafts +
     * 1} rows) at the state's position.
     */
    boolean canSpeculate(State state, int drafts) {
        synchronized (runner) {
            runner.use(state.sequence);
            runner.resumeAt(state.position());
            return runner.canDraft(drafts) && runner.canRead(EntryPoint.Kind.SCORE, drafts + 1);
        }
    }

    /** {@code drafts} tokens drafted after {@code seed}, the token at the state's position. */
    int[] draft(State state, int seed, int drafts) {
        synchronized (runner) {
            runner.use(state.sequence);
            runner.resumeAt(state.position());
            return runner.draft(seed, drafts);
        }
    }

    /** One context: a sequence of the runner and the logits of the last batch's retained rows. */
    public static final class State extends ContextState {
        private final HloRunner.Sequence sequence;
        private final MemoryView<MemorySegment> logits;
        private float[][] outputs = new float[0][];

        private State(
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena,
                HloRunner.Sequence sequence,
                int vocabulary) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            this.sequence = sequence;
            this.logits = Views.allocateF32(arena, vocabulary);
        }

        private void advance(int count, Batch.Outputs outputs) {
            advanceContext(count, outputs);
        }

        @Override
        protected void clearHistory() {
            outputs = new float[0][];
            HloRunner r = sequence.runner();
            synchronized (r) {
                r.use(sequence);
                r.reset();
            }
        }
    }

    private static HloRunner runnerOf(HloRunner.Sequence sequence) {
        return sequence.runner();
    }
}
