package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.llm.Generator.FinishReason;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.telemetry.SpeculationEvent;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.OptionalInt;
import java.util.Set;

/**
 * The draft-and-verify loop of {@code Qwen35Speculative} on an exported program: {@code draft_D}
 * drafts with the model's own draft head, one {@code score} call verifies the seed and the drafts
 * (logits of every row), and a rejected tail is rolled back with the state's checkpoint codec over
 * an empty span (its recurrent state and draft hidden row; KV rows past the accepted prefix are
 * written again by the next call) before the accepted prefix is read again.
 *
 * <p>Same acceptance as the Java loop (sample the target at every verified row, keep the draft
 * while it agrees), so with a greedy sampler the emitted tokens are the target's greedy tokens.
 */
final class HloSpeculative {

    private HloSpeculative() {}

    static SpeculationResult generate(
            HloLanguageModel<?> model,
            HloLanguageModel.State state,
            int maxTokens,
            long timeoutNanos,
            Set<Integer> stops,
            int depth,
            Sampler sampler,
            GenerationListener listener,
            SpeculationAudit audit) {
        if (depth < 1 || depth > 8) {
            throw new IllegalArgumentException("speculation depth " + depth + " outside 1..8");
        }
        if (!model.speculationReady()) {
            throw new IllegalStateException(
                    "the exported program has no draft entries, score entries or checkpoints");
        }
        depth =
                Math.min(
                        depth, Math.min(model.runner().maxDraftDepth(), state.batchCapacity() - 1));
        long started = System.nanoTime();
        SpeculationResult result;
        try (Arena arena = Arena.ofConfined()) {
            result =
                    walk(
                            model,
                            state,
                            maxTokens,
                            timeoutNanos,
                            stops,
                            depth,
                            sampler,
                            listener,
                            audit,
                            arena,
                            started);
        }
        SpeculationEvent event = new SpeculationEvent();
        if (event.isEnabled()) {
            event.draftedTokens = result.drafted();
            event.acceptedTokens = result.accepted();
            event.forwards = result.forwards();
            event.commit();
        }
        return result;
    }

    private static SpeculationResult walk(
            HloLanguageModel<?> model,
            HloLanguageModel.State state,
            int maxTokens,
            long timeoutNanos,
            Set<Integer> stops,
            int depth,
            Sampler sampler,
            GenerationListener listener,
            SpeculationAudit audit,
            Arena arena,
            long started) {
        long deadline =
                timeoutNanos > 0 && timeoutNanos <= Long.MAX_VALUE - started
                        ? started + timeoutNanos
                        : Long.MAX_VALUE;
        int vocab = model.configuration().vocabularySize();
        CheckpointCodec<HloLanguageModel.State> codec = model.checkpointCodec().orElseThrow();
        MemorySegment checkpoint = arena.allocate(Math.max(1, codec.byteSize(0)), 64);
        checkpoint = checkpoint.asSlice(0, codec.byteSize(0));
        IntSequence.Builder emitted = IntSequence.newBuilder();
        IntSequence.Builder committed = IntSequence.newBuilder();
        int drafted = 0, acceptedTotal = 0, forwards = 0;
        if (maxTokens == 0) {
            return result(
                    emitted,
                    committed,
                    OptionalInt.empty(),
                    FinishReason.LENGTH,
                    started,
                    drafted,
                    acceptedTotal,
                    forwards);
        }

        MemoryView<?> promptLogits = model.logits(state, state.outputCount() - 1);
        int pending = audit == null ? 0 : argmax(promptLogits, vocab);
        int next = sample(sampler, promptLogits, vocab);
        int[] targetArgmax = audit == null ? null : new int[depth + 1];

        FinishReason finish = FinishReason.LENGTH;
        while (emitted.size() < maxTokens
                && state.position() < state.contextCapacity()
                && System.nanoTime() < deadline) {
            int drafts =
                    Math.min(
                            depth,
                            Math.min(
                                    state.contextCapacity() - state.position() - 1,
                                    maxTokens - emitted.size() - 1));
            // near the end of the context a draft or score entry may no longer fit
            while (drafts > 0 && !model.canSpeculate(state, drafts)) {
                drafts--;
            }
            int[] candidates = new int[drafts + 1];
            int base = state.position();
            if (drafts > 0) {
                codec.capture(state, base, base, checkpoint);
            }

            candidates[0] = next;
            if (drafts > 0) {
                System.arraycopy(model.draft(state, next, drafts), 0, candidates, 1, drafts);
            }
            drafted += drafts;

            model.ingest(state, Batch.score(candidates));
            forwards++;

            int accepted = 0;
            int nextAfter = -1;
            while (accepted < drafts) {
                MemoryView<?> logits = model.logits(state, accepted);
                if (targetArgmax != null) {
                    targetArgmax[accepted] = argmax(logits, vocab);
                }
                int target = sample(sampler, logits, vocab);
                if (candidates[accepted + 1] == target) {
                    accepted++;
                } else {
                    nextAfter = target;
                    break;
                }
            }
            if (nextAfter < 0) {
                MemoryView<?> logits = model.logits(state, accepted);
                if (targetArgmax != null) {
                    targetArgmax[accepted] = argmax(logits, vocab);
                }
                nextAfter = sample(sampler, logits, vocab);
            }
            acceptedTotal += accepted;

            int stop = -1;
            for (int i = 0; i <= accepted && stop < 0; i++) {
                if (stops.contains(candidates[i])) {
                    stop = i;
                }
            }
            int keep = stop >= 0 ? stop + 1 : accepted + 1;

            if (keep < drafts + 1) {
                codec.restore(state, base, base, checkpoint);
                state.resumeAt(base);
                int[] prefix = java.util.Arrays.copyOf(candidates, keep);
                // the logits are known (nextAfter): one forward call re-reads the prefix
                model.ingest(state, keep == 1 ? Batch.step(prefix[0]) : Batch.prefill(prefix));
                forwards++;
            }

            for (int i = 0; i < keep; i++) {
                committed.add(candidates[i]);
                if (listener != null) {
                    listener.onIngested(candidates[i]);
                }
            }

            boolean aborted = false;
            for (int i = 0; i < keep && (stop < 0 || i < stop); i++) {
                emitted.add(candidates[i]);
                if (audit != null) {
                    audit.onEmit(candidates[i], i == 0 ? pending : targetArgmax[i - 1]);
                }
                if (listener != null && !listener.onToken(candidates[i])) {
                    aborted = true;
                    break;
                }
                if (emitted.size() >= maxTokens) {
                    return result(
                            emitted,
                            committed,
                            OptionalInt.empty(),
                            FinishReason.LENGTH,
                            started,
                            drafted,
                            acceptedTotal,
                            forwards);
                }
            }
            if (audit != null) {
                pending = targetArgmax[accepted];
            }
            next = nextAfter;

            if (aborted) {
                return result(
                        emitted,
                        committed,
                        OptionalInt.empty(),
                        FinishReason.ABORT,
                        started,
                        drafted,
                        acceptedTotal,
                        forwards);
            }
            if (stop >= 0) {
                if (listener != null) {
                    listener.onToken(candidates[stop]);
                }
                return result(
                        emitted,
                        committed,
                        OptionalInt.of(candidates[stop]),
                        FinishReason.STOP,
                        started,
                        drafted,
                        acceptedTotal,
                        forwards);
            }
        }
        if (System.nanoTime() >= deadline && emitted.size() < maxTokens) {
            finish = FinishReason.TIMEOUT;
        }
        return result(
                emitted,
                committed,
                OptionalInt.empty(),
                finish,
                started,
                drafted,
                acceptedTotal,
                forwards);
    }

    private static int sample(Sampler sampler, MemoryView<?> logits, int vocabularySize) {
        int token = sampler.sampleToken(logits);
        if (token < 0 || token >= vocabularySize) {
            throw new IllegalArgumentException(
                    "sampler returned token id " + token + " outside [0," + vocabularySize + ")");
        }
        return token;
    }

    private static int argmax(MemoryView<?> logits, int vocab) {
        return Ops.argmax(Views.castToSegmentBacked(logits, "logits"), 0, vocab);
    }

    private static SpeculationResult result(
            IntSequence.Builder emitted,
            IntSequence.Builder committed,
            OptionalInt stop,
            FinishReason finish,
            long started,
            int drafted,
            int accepted,
            int forwards) {
        return new SpeculationResult(
                emitted.build(),
                committed.build(),
                stop,
                finish,
                Duration.ofNanos(System.nanoTime() - started),
                drafted,
                accepted,
                forwards);
    }
}
