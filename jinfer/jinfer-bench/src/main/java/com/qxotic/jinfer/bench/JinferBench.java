package com.qxotic.jinfer.bench;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.json.Json;
import com.qxotic.jam.JAM;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.RuntimeFlags;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.models.lfm3.Lfm3;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/**
 * A llama-bench-parity harness driving every model through the generic loader ({@link Models#load}
 * - any architecture on the classpath runs, no per-model code). The llama-bench approach ({@code
 * tools/llama-bench/llama-bench.cpp}), point by point:
 *
 * <ul>
 *   <li>pp512 / tg128 are SEPARATE tests, each with its own context sized exactly to the work
 *       ({@code n_ctx = n_prompt} for pp, {@code n_ctx = n_gen} for tg - llama-bench derives {@code
 *       n_prompt + n_gen + n_depth} per instance, and each instance sets the other count to 0);
 *       {@code --ctx} overrides both
 *   <li>ONE state per test, {@code reset()} before every warmup pass and every timed rep -
 *       llama-bench's {@code llama_memory_clear} per rep on a reused context. No allocation or
 *       page-fault cost inside the timed region
 *   <li>pp: the full prompt ingested in chunks of 512 - llama-bench's compute-graph width ({@code
 *       -ub 512}; its {@code -b 2048} only caps tokens per decode CALL, ggml still computes 512-row
 *       ubatches). One vocab projection for the last token, charged inside the timed region, as
 *       llama_decode does
 *   <li>tg: from a CLEARED (empty) state, {@code n} single-token decodes at positions 0..n-1, all
 *       timed - the first token goes in INSIDE the timed loop, like llama-bench's {@code test_gen}.
 *       Logits projected every step, never argmaxed: llama-bench feeds back {@code rand() %
 *       n_vocab}, this feeds a cheap LCG successor (throughput is content-independent for dense
 *       models; MoE routing sees pseudo-random tokens either way)
 *   <li>threads: the engine's own defaults (P-cores on Apple Silicon, matching {@code
 *       common_cpu_get_num_math}); {@code -t} forces the SAME count for pp and tg ({@code
 *       llama_set_n_threads(ctx, t, t)}), plus the JAM thread-count guard
 *   <li>reporting: mean ± stddev of per-rep tokens/second - llama-bench's avg_ts / stdev_ts
 * </ul>
 *
 * Deliberate deltas, all JVM-necessitated or immaterial: warmup is ADAPTIVE (full-test passes until
 * throughput settles within 3% over a window of 3, min {@code -w}, max 30) instead of llama-bench's
 * single warmup run - native code needs one pass, the JIT needs several; {@code --no-warmup} skips
 * it. Tokens are synthetic in-range ids, not real BOS/rand. Threadpool priority/polling ({@code
 * poll=50}) has no Java analog. Loading is direct ({@code Models.load}) and never timed.
 *
 * <p>Beyond the parity tests, each model also gets a CAPABILITIES pass through {@link ChatEngine}
 * (the layer where the machinery lives): time to first token, prompt-cache hit latency, MTP draft
 * acceptance and net decode speedup (skipped when the model carries no draft head), and - with
 * {@code --media <file>} and a vision port - projected-media cold versus warm latency. State
 * allocation time and peak RSS (VmHWM) are reported per model.
 *
 * <p>Every measurement is warmed up first: the parity tests adaptively (above), each capability
 * metric with {@code --cap-warmup} unrecorded rounds before {@code --cap-reps} recorded ones
 * (median reported), and the {@code --check} greedy run after {@code --check-warmup} identical
 * runs.
 *
 * <p>{@code --json <file>} also writes the run as one JSON document ({@link BenchJson}): the same
 * numbers with every repetition, plus what the tables leave out - load time, the model class that
 * actually ran (a Java port or a StableHLO runner), and the backend settings in effect.
 *
 * <pre>jinfer-bench -m model.gguf [-m ...] [-p 512] [-n 128] [-d 0] [-r 5] [-w 2] [--ctx N]
 *                  [--media image.png] [--json report.json]</pre>
 */
public final class JinferBench {

    /**
     * Compute-graph width for prefill chunks - llama-bench's {@code -ub 512}. Pinned here rather
     * than inherited from {@code RuntimeFlags.BATCH_CAPACITY} so an ambient {@code
     * -Djinfer.batchCapacity} cannot silently change what is measured.
     */
    private static final int UBATCH = 512;

    public static void main(String[] args) throws Exception {
        List<String> models = new ArrayList<>();
        Map<String, Path> companions = new LinkedHashMap<>();
        int p = 512, n = 128, depth = 0, reps = 5, warmup = 2, ctx = 0, threads = 0;
        int capWarmup = 2, capReps = 3, checkSteps = 0, checkWarmup = 3;
        boolean noWarmup = false, runCapabilities = true;
        Path media = null, json = null;
        String expectBackend = null;
        boolean pSet = false, nSet = false;
        Path qualityRef = null;
        boolean smoke = false;
        QualityMetrics.RoleFilter qualityRole = QualityMetrics.RoleFilter.ASSISTANT;
        QualityBench.EvalPath qualityPath = QualityBench.EvalPath.DECODE;
        int qualityMaxContext = 5120;
        int qualityBatch = 512;
        int qualityBoot = 2000;
        Path qualityDump = null;
        Path qualityInput = null;
        Path qualityCompare = null;
        Path qualityJson = null;
        double gateKld = Double.NaN;
        double gateTop1 = Double.NaN;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "-m", "--model" -> models.add(args[++i]);
                case "--with" -> {
                    // CLI convention: --with media=<mmproj.gguf> attaches a companion
                    String[] kv = args[++i].split("=", 2);
                    if (kv.length != 2) {
                        System.err.println("--with expects capability=path, got: " + args[i]);
                        System.exit(2);
                    }
                    companions.put(kv[0], Path.of(kv[1]));
                }
                case "-p", "--n-prompt" -> {
                    p = Integer.parseInt(args[++i]);
                    pSet = true;
                }
                case "-n", "--n-gen" -> {
                    n = Integer.parseInt(args[++i]);
                    nSet = true;
                }
                case "-d", "--n-depth" -> depth = Integer.parseInt(args[++i]);
                case "-r", "--repetitions" -> reps = Integer.parseInt(args[++i]);
                case "-w", "--warmup" -> warmup = Integer.parseInt(args[++i]);
                case "--no-warmup" -> noWarmup = true;
                case "--no-capabilities" -> runCapabilities = false;
                case "--cap-warmup" -> capWarmup = Integer.parseInt(args[++i]);
                case "--cap-reps" -> capReps = Integer.parseInt(args[++i]);
                case "--check" -> checkSteps = Integer.parseInt(args[++i]);
                case "--check-warmup" -> checkWarmup = Integer.parseInt(args[++i]);
                case "--ctx" -> ctx = Integer.parseInt(args[++i]);
                case "-t", "--threads" -> threads = Integer.parseInt(args[++i]);
                case "--media" -> media = Path.of(args[++i]);
                case "--quality" -> qualityRef = Path.of(args[++i]);
                case "--smoke" -> smoke = true;
                case "--quality-role" -> qualityRole = QualityMetrics.RoleFilter.parse(args[++i]);
                case "--quality-path" -> qualityPath = QualityBench.EvalPath.parse(args[++i]);
                case "--quality-max-context" -> qualityMaxContext = Integer.parseInt(args[++i]);
                case "-b", "--batch" -> qualityBatch = Integer.parseInt(args[++i]);
                case "--quality-boot" -> qualityBoot = Integer.parseInt(args[++i]);
                case "--quality-dump" -> qualityDump = Path.of(args[++i]);
                case "--quality-input" -> qualityInput = Path.of(args[++i]);
                case "--quality-compare" -> qualityCompare = Path.of(args[++i]);
                case "--quality-json" -> qualityJson = Path.of(args[++i]);
                case "--gate-kld" -> gateKld = Double.parseDouble(args[++i]);
                case "--gate-top1" -> gateTop1 = Double.parseDouble(args[++i]);
                case "--json" -> json = Path.of(args[++i]);
                case "--expect-backend" -> expectBackend = args[++i];
                case "-h", "--help" -> {
                    usage(System.out);
                    return;
                }
                default -> {
                    System.err.println("unknown option: " + args[i]);
                    usage(System.err);
                    System.exit(2);
                }
            }
        }
        if (reps < 1) throw new IllegalArgumentException("repetitions must be >= 1, got: " + reps);
        if (capReps < 1 || capWarmup < 0 || checkWarmup < 0 || checkSteps < 0)
            throw new IllegalArgumentException(
                    "--cap-reps must be >= 1; --cap-warmup, --check, --check-warmup >= 0");
        if (models.isEmpty() && !(qualityRef != null && qualityInput != null)) {
            usage(System.err);
            System.exit(2);
        }
        if (depth < 0) throw new IllegalArgumentException("n-depth must be >= 0");

        // -t sets the engine's one thread budget (BEFORE RuntimeFlags initializes); without it
        // the run measures the engine's own default - one thread per physical core.
        if (threads > 0) System.setProperty("jinfer.threads", Integer.toString(threads));
        boolean threadsRequested = threads > 0;
        if (qualityRef != null) {
            if (qualityInput != null && !models.isEmpty()) {
                throw new IllegalArgumentException(
                        "--model and --quality-input are mutually exclusive");
            }
            if (qualityInput == null
                    && models.size() > 1
                    && (qualityDump != null || qualityJson != null)) {
                throw new IllegalArgumentException(
                        "--quality-dump and --quality-json require a single --model");
            }
        }
        boolean runThroughput = (qualityRef == null || pSet || nSet) && !models.isEmpty();
        if (runThroughput) {
            System.out.println(header(threadsRequested));
        }
        if (threads <= 0) threads = RuntimeFlags.THREADS;
        BenchJson report =
                json == null
                        ? null
                        : new BenchJson(
                                runtimeJson(threadsRequested),
                                paramsJson(
                                        p,
                                        n,
                                        depth,
                                        reps,
                                        warmup,
                                        noWarmup,
                                        ctx,
                                        runCapabilities,
                                        capWarmup,
                                        capReps,
                                        checkSteps,
                                        checkWarmup));

        if (runThroughput) {
            List<Row> rows = new ArrayList<>();
            List<CapRow> caps = new ArrayList<>();
            for (String path : models) {
                System.err.printf("loading %s ...%n", path);
                long loadStart = System.nanoTime();
                BenchModel<?> bench = BenchModel.open(Path.of(path), companions);
                double loadMs = (System.nanoTime() - loadStart) / 1e6;
                String name = name(path);
                Map<String, Object> backend = backendDescription(bench.loaded.model());
                System.err.printf("  backend: %s %s%n", backend.get("id"), backend);
                if (expectBackend != null && !expectBackend.equals(backend.get("id"))) {
                    System.err.printf(
                            "jinfer-bench: %s ran on %s, not on the expected %s%n",
                            name, backend.get("id"), expectBackend);
                    System.exit(3);
                }
                int firstRow = rows.size();
                CapRow cap = null;
                String suffix = depth == 0 ? "" : "@d" + depth;
                if (bench.decision)
                    System.err.printf(
                            "  %s is a decision model: it reads a whole prompt into an empty state,"
                                    + " so only pp at depth 0 runs%n",
                            name);
                if (p > 0 && !(bench.decision && depth > 0))
                    rows.add(
                            measure(
                                    bench,
                                    name,
                                    threads,
                                    "pp" + p + suffix,
                                    p,
                                    true,
                                    depth,
                                    ctx != 0 ? ctx : Math.addExact(depth, p),
                                    warmup,
                                    reps,
                                    noWarmup));
                if (n > 0 && !bench.decision)
                    rows.add(
                            measure(
                                    bench,
                                    name,
                                    threads,
                                    "tg" + n + suffix,
                                    n,
                                    false,
                                    depth,
                                    ctx != 0 ? ctx : Math.addExact(depth, n),
                                    warmup,
                                    reps,
                                    noWarmup));
                Map<String, Object> check = null;
                if (checkSteps > 0 && !bench.decision) {
                    try {
                        check = check(bench, checkSteps, checkWarmup);
                    } catch (RuntimeException failed) {
                        System.err.printf("  check failed: %s%n", failed);
                        check = Map.of("error", String.valueOf(failed));
                    }
                }
                if (runCapabilities && !bench.decision) {
                    try {
                        cap =
                                capabilities(
                                        bench,
                                        name,
                                        p > 0 ? p : 512,
                                        Math.max(n, 16),
                                        media,
                                        capWarmup,
                                        capReps);
                    } catch (RuntimeException failed) {
                        // the throughput rows stand; the report says why this pass is missing (e.g.
                        // a
                        // StableHLO program exported with a context below the engine's)
                        System.err.printf("  capabilities failed: %s%n", failed);
                        cap = failedCapabilities(name, failed);
                    }
                    caps.add(cap);
                }
                if (report != null) {
                    report.addModel(
                            modelJson(
                                    Path.of(path),
                                    name,
                                    bench,
                                    loadMs,
                                    backend,
                                    rows.subList(firstRow, rows.size()),
                                    cap,
                                    check));
                    report.write(json);
                }
            }
            printTable(rows);
            if (!caps.isEmpty()) printCaps(caps);
        }

        if (qualityRef != null) {
            if (qualityInput != null) {
                int code =
                        QualityBench.run(
                                new QualityBench.Options(
                                        null,
                                        companions,
                                        qualityRef,
                                        smoke,
                                        qualityRole,
                                        qualityPath,
                                        qualityMaxContext,
                                        qualityBatch,
                                        qualityBoot,
                                        threads,
                                        qualityDump,
                                        qualityInput,
                                        qualityCompare,
                                        qualityJson,
                                        gateKld,
                                        gateTop1));
                if (code != 0) System.exit(code);
            } else {
                int exitCode = 0;
                for (String path : models) {
                    if (runThroughput) System.out.println();
                    int code =
                            QualityBench.run(
                                    new QualityBench.Options(
                                            Path.of(path),
                                            companions,
                                            qualityRef,
                                            smoke,
                                            qualityRole,
                                            qualityPath,
                                            qualityMaxContext,
                                            qualityBatch,
                                            qualityBoot,
                                            threads,
                                            qualityDump,
                                            null,
                                            qualityCompare,
                                            qualityJson,
                                            gateKld,
                                            gateTop1));
                    if (code != 0) exitCode = code;
                }
                if (exitCode != 0) System.exit(exitCode);
            }
        }
    }

    /**
     * The one model wrapper: whatever {@link Models#load} resolves, driven at the raw boundary
     * (state/batch/logits) for the llama-bench-parity tests and through {@link ChatEngine} for the
     * capability metrics. States are owned-arena, GC/Cleaner-freed - allocation never enters a
     * timed region.
     */
    static final class BenchModel<S extends ContextState> {
        final LoadedModel<S> loaded;

        /** A decision checkpoint's network: it reads a prompt both ways and generates nothing. */
        final boolean decision;

        private S state;
        private CheckpointCodec<S> depthCodec;
        private MemorySegment depthSnapshot;

        private BenchModel(LoadedModel<S> loaded, boolean decision) {
            this.loaded = loaded;
            this.decision = decision;
        }

        @SuppressWarnings("unchecked")
        static BenchModel<?> open(Path path, Map<String, Path> companions) throws IOException {
            try {
                return new BenchModel<>(
                        (LoadedModel<ContextState>) Models.load(path, Arena.ofAuto(), companions),
                        false);
            } catch (ModelProvider.IncompatibleModelException e) {
                BenchModel<?> decision = openDecision(path);
                if (decision == null) throw e;
                return decision;
            }
        }

        /**
         * A decision checkpoint (d1, d3) is no language model to chat with, so {@link Models#load}
         * refuses it; its network still ingests a prompt, both ways in its full-attention layers,
         * which is what {@code llama-bench -p} times on the same file. Null for any other file.
         */
        static BenchModel<?> openDecision(Path path) throws IOException {
            GGUF gguf = GGUF.read(GGUF.splitPaths(path).getFirst());
            String arch = gguf.getStringOrDefault("general.architecture", "");
            if (gguf.getValueOrDefault(boolean.class, arch + ".attention.causal", true))
                return null;
            return switch (arch) {
                case "lfm3" -> {
                    Lfm3 model = Lfm3.loadModel(path, Arena.ofAuto());
                    yield network(model, model.tokenizer(), path);
                }
                case "qwen35", "qwen35moe" -> {
                    Qwen35 model = Qwen35.loadModel(path, Arena.ofAuto());
                    yield network(model, model.tokenizer(), path);
                }
                default -> null;
            };
        }

        private static <S extends ContextState> BenchModel<S> network(
                LanguageModel<?, ?, S> model, Tokenizer tokenizer, Path path) {
            return new BenchModel<>(
                    new LoadedModel<>(
                            model,
                            tokenizer,
                            "",
                            Set.of(),
                            Models.modelSeed(path),
                            Optional.empty(),
                            LoadedModel.SamplingDefaults.NONE),
                    true);
        }

        int vocab() {
            return loaded.model().configuration().vocabularySize();
        }

        /** Times the allocation; the caller reports it. */
        long newState(int ctx, int batch) {
            long t0 = System.nanoTime();
            state = loaded.model().newState(ctx, batch);
            return System.nanoTime() - t0;
        }

        /** llama_memory_clear: KV/conv state back to empty, same buffers. */
        void reset() {
            state.reset();
        }

        void prepareDepth(int[] prefix) {
            depthCodec = null;
            depthSnapshot = null;
            if (prefix.length == 0) return;
            reset();
            ingestPrefill(prefix);
            loaded.model()
                    .checkpointCodec()
                    .ifPresent(
                            codec -> {
                                depthCodec = codec;
                                depthSnapshot =
                                        MemorySegment.ofArray(
                                                new byte[Math.toIntExact(codec.byteSize(0))]);
                                codec.capture(state, prefix.length, prefix.length, depthSnapshot);
                            });
        }

        void resetToDepth(int[] prefix) {
            reset();
            if (prefix.length == 0) return;
            if (depthSnapshot == null) {
                ingestPrefill(prefix);
            } else {
                depthCodec.restore(state, prefix.length, prefix.length, depthSnapshot);
                state.resumeAt(prefix.length);
            }
        }

        void ingestPrefill(int[] prompt) {
            for (Batch b : Batch.prepare(List.of(Batch.prefill(prompt)), state.batchCapacity())) {
                loaded.model().ingest(state, b);
            }
        }

        void ingestStep(int tok) {
            loaded.model().ingest(state, Batch.step(tok));
        }

        /** The last output row's logits, read back to the heap. */
        float[] logits() {
            return Views.toFloatArray(
                    Views.castToSegmentBacked(loaded.model().logits(state), "logits"), "logits");
        }

        float logits0() {
            return Views.getFloat(
                    Views.castToSegmentBacked(loaded.model().logits(state), "logits"), 0, "logits");
        }
    }

    /**
     * One llama-bench test: ONE state sized to the work, adaptive warmup (llama-bench's single
     * warmup pass is not enough for the JIT), then timed reps. Every pass starts with {@code
     * reset()} - llama-bench's per-rep {@code llama_memory_clear}.
     */
    private static Row measure(
            BenchModel<?> model,
            String name,
            int threads,
            String test,
            int count,
            boolean prefill,
            int depth,
            int ctx,
            int minWarmup,
            int reps,
            boolean noWarmup) {
        int vocab = model.vocab();
        int[] prompt = prefill ? fillerTokens(vocab, count) : null;
        int[] prefix = fillerTokens(vocab, depth);
        // a decision checkpoint reads its prompt both ways, so in one batch (llama-bench -ub N)
        int batch = model.decision ? count : UBATCH;
        model.newState(ctx, batch);
        System.err.printf("  %-12s state: ctx=%d depth=%d batch=%d%n", test, ctx, depth, batch);
        model.prepareDepth(prefix);

        int passes = 0;
        boolean settled = false;
        List<Double> warmupTps = new ArrayList<>();
        if (noWarmup) {
            System.err.printf("  %-6s warmup skipped (--no-warmup)%n", test);
        } else {
            final double TOL = 0.03;
            final int WINDOW = 3, MAX = Math.max(minWarmup, 30);
            double[] recent = new double[WINDOW];
            while (passes < MAX) {
                double t = runOnce(model, prefix, prompt, count, prefill, vocab);
                warmupTps.add(t);
                recent[passes % WINDOW] = t;
                passes++;
                System.err.printf("  %-6s [warmup %2d] %8.2f t/s%n", test, passes, t);
                if (passes >= Math.max(minWarmup, WINDOW)) {
                    double lo = Double.MAX_VALUE, hi = 0;
                    for (double v : recent) {
                        lo = Math.min(lo, v);
                        hi = Math.max(hi, v);
                    }
                    if ((hi - lo) / lo < TOL) {
                        settled = true;
                        break;
                    }
                }
            }
            if (settled) {
                System.err.printf("  %-6s stabilized after %d warmup passes%n", test, passes);
            } else {
                // reported, not fatal: the reps still run, the report marks them unsettled
                System.err.printf(
                        "  %-6s NOT stabilized after %d warmup passes (3%% over 3): noisy"
                                + " machine?%n",
                        test, passes);
            }
        }

        double[] tps = new double[reps];
        for (int i = 0; i < reps; i++) {
            tps[i] = runOnce(model, prefix, prompt, count, prefill, vocab);
            System.err.printf("  %-6s [rep    %2d] %8.2f t/s%n", test, i, tps[i]);
        }
        return new Row(
                name,
                threads,
                test,
                mean(tps),
                stddev(tps),
                prefill ? "pp" : "tg",
                count,
                depth,
                ctx,
                batch,
                passes,
                settled,
                warmupTps.stream().mapToDouble(Double::doubleValue).toArray(),
                tps);
    }

    /**
     * One pass, timed exactly as llama-bench times: the clock spans the prompt processing (pp)
     * resp. the full generation loop from an EMPTY state (tg), nothing else. Both include the vocab
     * projection llama_decode computes for the last token of a batch / each step.
     */
    private static double runOnce(
            BenchModel<?> model,
            int[] prefix,
            int[] prompt,
            int count,
            boolean prefill,
            int vocab) {
        model.resetToDepth(prefix); // prefix restore/replay is outside the timed region
        if (prefill) {
            long t0 = System.nanoTime();
            model.ingestPrefill(prompt);
            sink += model.logits0();
            return count / ((System.nanoTime() - t0) / 1e9);
        }
        int tok = nextToken(1, vocab); // llama-bench's BOS-or-rand first token, fed inside the loop
        long t0 = System.nanoTime();
        for (int g = 0; g < count; g++) {
            model.ingestStep(tok);
            // Project to logits (llama_decode does) but do NOT argmax: llama-bench never reads
            // them, it feeds back `rand() % n_vocab`.
            sink += model.logits0();
            tok = nextToken(tok, vocab);
        }
        return count / ((System.nanoTime() - t0) / 1e9);
    }

    /** Consumed so the logits projection cannot be optimized away; never read. */
    private static volatile float sink;

    /** A cheap in-range successor, standing in for llama-bench's {@code rand() % n_vocab}. */
    private static int nextToken(int previous, int vocab) {
        return (previous * 1103515245 + 12345 & 0x7fffffff) % vocab;
    }

    /** Synthetic in-range token ids - throughput is content-independent. */
    private static int[] fillerTokens(int vocab, int count) {
        return fillerTokens(vocab, count, 0);
    }

    /** Filler variant {@code seed}: from its first token on, unlike any other seed's. */
    private static int[] fillerTokens(int vocab, int count, int seed) {
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) ids[i] = (int) ((i * 17L + 1 + seed * 7919L) % vocab);
        return ids;
    }

    // ---- correctness: a warmed-up greedy run other backends are compared against ----

    /**
     * The fixed text every backend continues; encoded without chat template, after the model's
     * prompt start ({@link ChatTemplate#promptStart}: its BOS, if it wants one), as {@code
     * ChatEngine.prepareRaw} feeds a raw prompt. Without it some models (LFM2.5) only emit '.' then
     * their end-of-turn token, a check that says little.
     */
    static final String CHECK_TEXT =
            "The Eiffel Tower is in Paris, the capital of France. The capital of Italy is";

    /** Top entries recorded per greedy step: the argmax and the runners-up (ties, margins). */
    private static final int CHECK_TOP = 5;

    /**
     * Greedy decode of {@code steps} tokens after {@link #CHECK_TEXT}, run {@code warmup + 1}
     * times; the last run is recorded. Cold JIT code is not bit-reproducible (logit drift up to a
     * few 1e-2 on real models), so comparing backends on a first run would compare warm-up states,
     * not backends. The record carries the token ids, the top logits of every step, the full logits
     * after the prompt (base64 little-endian f32), and how the last run differs from the one before
     * it ({@code repeat_*}: a backend that is not repeatable with itself cannot be held to a
     * tolerance against another).
     */
    private static Map<String, Object> check(BenchModel<?> bench, int steps, int warmup) {
        IntSequence start =
                bench.loaded.template().map(ChatTemplate::promptStart).orElse(IntSequence.empty());
        IntSequence text = IntSequence.wrap(bench.loaded.tokenizer().encodeToArray(CHECK_TEXT));
        int[] prompt = text.startsWith(start) ? text.toArray() : start.concat(text).toArray();
        bench.newState(prompt.length + steps + 1, UBATCH);
        Greedy previous = null, last = null;
        for (int run = 0; run <= warmup; run++) {
            previous = last;
            last = greedy(bench, prompt, steps);
        }
        Map<String, Object> c = new LinkedHashMap<>();
        c.put("text", CHECK_TEXT);
        c.put("prompt_start", BenchJson.ints(start.toArray()));
        c.put("prompt_ids", BenchJson.ints(prompt));
        c.put("steps", steps);
        c.put("warmup_runs", warmup);
        c.put("ids", BenchJson.ints(last.ids));
        List<Object> top = new ArrayList<>();
        for (int s = 0; s < steps; s++) {
            Map<String, Object> t = new LinkedHashMap<>();
            t.put("ids", BenchJson.ints(last.topIds[s]));
            t.put("logits", BenchJson.numbers(toDoubles(last.topLogits[s])));
            top.add(t);
        }
        c.put("top", top);
        if (previous != null) {
            c.put("repeat_same_ids", Arrays.equals(previous.ids, last.ids));
            c.put("repeat_max_abs", BenchJson.number(maxAbsDiff(previous.first, last.first)));
        }
        java.nio.ByteBuffer bytes =
                java.nio.ByteBuffer.allocate(last.first.length * Float.BYTES)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(last.first);
        c.put("first_logits_f32le", java.util.Base64.getEncoder().encodeToString(bytes.array()));
        System.err.printf(
                "  check  %d greedy tokens after %d warm-up runs: %s%s%n",
                steps,
                warmup,
                Arrays.toString(Arrays.copyOf(last.ids, Math.min(8, steps))),
                previous == null
                        ? ""
                        : String.format(
                                ", repeat max|d| %.2e%s",
                                maxAbsDiff(previous.first, last.first),
                                Arrays.equals(previous.ids, last.ids) ? "" : ", ids DIFFER"));
        return c;
    }

    private record Greedy(int[] ids, int[][] topIds, float[][] topLogits, float[] first) {}

    private static Greedy greedy(BenchModel<?> bench, int[] prompt, int steps) {
        int[] ids = new int[steps];
        int[][] topIds = new int[steps][];
        float[][] topLogits = new float[steps][];
        float[] first = null;
        bench.reset();
        bench.ingestPrefill(prompt);
        for (int s = 0; s < steps; s++) {
            if (s > 0) bench.ingestStep(ids[s - 1]);
            float[] logits = bench.logits();
            if (s == 0) first = logits;
            topIds[s] = topK(logits, CHECK_TOP);
            topLogits[s] = new float[topIds[s].length];
            for (int k = 0; k < topIds[s].length; k++) topLogits[s][k] = logits[topIds[s][k]];
            ids[s] = topIds[s][0];
        }
        return new Greedy(ids, topIds, topLogits, first);
    }

    /** Indices of the k largest values, largest first; ties to the lower index (argmax rule). */
    static int[] topK(float[] xs, int k) {
        int[] best = new int[Math.min(k, xs.length)];
        Arrays.fill(best, -1);
        for (int i = 0; i < xs.length; i++) {
            for (int j = 0; j < best.length; j++) {
                if (best[j] < 0 || xs[i] > xs[best[j]]) {
                    System.arraycopy(best, j, best, j + 1, best.length - j - 1);
                    best[j] = i;
                    break;
                }
            }
        }
        return best;
    }

    static double maxAbsDiff(float[] a, float[] b) {
        double max = 0;
        for (int i = 0; i < Math.min(a.length, b.length); i++)
            max = Math.max(max, Math.abs((double) a[i] - b[i]));
        return max;
    }

    private static double[] toDoubles(float[] xs) {
        double[] out = new double[xs.length];
        for (int i = 0; i < xs.length; i++) out[i] = xs[i];
        return out;
    }

    // ---- capabilities: the engine-level metrics (cache, MTP, media live in ChatEngine) ----

    private record CapRow(
            String model,
            String stateAllocMs,
            String ttftMs,
            String cacheHit,
            String mtp,
            String media,
            String peakRssMb,
            Map<String, Object> json) {}

    private static CapRow capabilities(
            BenchModel<?> bench,
            String name,
            int promptLen,
            int gen,
            Path mediaPath,
            int warmupRounds,
            int rounds)
            throws Exception {
        // state allocation, timed once on a capabilities-sized state (JIT-warm by now)
        long allocNanos = bench.newState(promptLen + gen + 16, UBATCH);
        String allocMs = String.format("%.1f", allocNanos / 1e6);

        String ttft = "n/a", cache = "n/a", mtp = "no draft head", media = "n/a";
        Map<String, Object> json = new LinkedHashMap<>();
        json.put("state_ms", BenchJson.number(allocNanos / 1e6));
        json.put("ttft_ms", Json.NULL);
        json.put("cache_hit_ms", Json.NULL);
        json.put("cache_full_ms", Json.NULL);
        json.put("cache_restored", Json.NULL);
        json.put("mtp_accepted_pct", Json.NULL);
        json.put("mtp_speedup", Json.NULL);
        json.put("media_cold_ms", Json.NULL);
        json.put("media_warm_ms", Json.NULL);
        json.put("warmup_rounds", warmupRounds);
        json.put("rounds", rounds);
        Map<String, Object> samples = new LinkedHashMap<>();
        json.put("samples", samples);
        // two engines over ONE loaded model: the cached one and its no-cache control (cache-hit
        // latency only means something against a full re-prefill of the same follow-up)
        PromptCache.Options noCache =
                PromptCache.Options.DEFAULTS.withRetainedSessions(0).withBlockBudget(0);
        try (ChatEngine engine = new ChatEngine(bench.loaded, name, PromptCache.Options.DEFAULTS);
                ChatEngine control = new ChatEngine(bench.loaded, name, noCache)) {
            Sampler greedy = Sampling.GREEDY.sampler(bench.vocab());

            // Every metric runs warmupRounds unrecorded rounds, then `rounds` recorded ones and
            // reports the median: the engine paths (sampler, cache bookkeeping, template, media
            // projector) are code the parity tests never ran, so a single first call measures the
            // JIT, not the model. Each round has its OWN prompt, so a round's cold request never
            // hits a previous round's cache.
            double[] ttfts = new double[rounds], hits = new double[rounds];
            double[] fulls = new double[rounds];
            int restored = 0;
            boolean hitAlways = true;
            for (int round = -warmupRounds; round < rounds; round++) {
                int[] prompt = fillerTokens(bench.vocab(), promptLen, round + warmupRounds);
                // TTFT: a cold request's promptTime is prefill + first-token projection
                ChatEngine.Completion cold = complete(engine, prompt, greedy, gen);
                // cache hit: TURN 2 - the cache's session law is "the prompt strictly extends a
                // retained stream", so the workload is prompt + reply + a small delta, never a
                // repeated identical prompt (a single-batch prompt cannot full-hit by
                // construction: resume stops one position short, the last token recomputes)
                int[] followUp = followUp(prompt, cold.result().tokens(), bench.vocab());
                ChatEngine.Completion hit = complete(engine, followUp, greedy, gen);
                ChatEngine.Completion full =
                        hit.restoredTokens() > 0 ? complete(control, followUp, greedy, gen) : null;
                if (round < 0) continue;
                ttfts[round] = cold.result().promptTime().toNanos() / 1e6;
                if (full == null) {
                    hitAlways = false;
                } else {
                    hits[round] = hit.result().promptTime().toNanos() / 1e6;
                    fulls[round] = full.result().promptTime().toNanos() / 1e6;
                    restored = hit.restoredTokens();
                }
            }
            double ttftMs = median(ttfts);
            ttft = String.format("%.1f", ttftMs);
            json.put("ttft_ms", BenchJson.number(ttftMs));
            samples.put("ttft_ms", BenchJson.numbers(ttfts));
            if (hitAlways) {
                double hitMs = median(hits), fullMs = median(fulls);
                json.put("cache_hit_ms", BenchJson.number(hitMs));
                json.put("cache_full_ms", BenchJson.number(fullMs));
                json.put("cache_restored", restored);
                samples.put("cache_hit_ms", BenchJson.numbers(hits));
                samples.put("cache_full_ms", BenchJson.numbers(fulls));
                cache =
                        String.format(
                                "%.1f vs %.1f (%.1fx, %d restored)",
                                hitMs, fullMs, fullMs / hitMs, restored);
            }

            // MTP: decode with and without the draft head; acceptance from the pass itself. On
            // a REAL prompt through the chat template: a draft head predicts predictable text,
            // and the filler tokens the other cells use are, by construction, unpredictable
            // (they measured 0% accepted where the CLI measures a third on prose)
            if (engine.speculationReady()) {
                ChatEngine.Request ask = textRequest("Explain how a hash map works.", gen);
                double[] speedups = new double[rounds], accepted = new double[rounds];
                for (int round = -warmupRounds; round < rounds; round++) {
                    engine.speculationDepth(0);
                    ChatEngine.Completion plain = complete(engine, ask);
                    engine.speculationDepth(4);
                    ChatEngine.Completion drafted = complete(engine, ask);
                    if (round < 0) continue;
                    speedups[round] = decodeTps(drafted) / decodeTps(plain);
                    accepted[round] =
                            drafted.speculated()
                                    .map(s -> 100.0 * s.accepted() / Math.max(1, s.drafted()))
                                    .orElse(Double.NaN);
                }
                double acceptedPct = median(accepted), speedup = median(speedups);
                if (!Double.isNaN(acceptedPct)) {
                    json.put("mtp_accepted_pct", BenchJson.number(acceptedPct));
                    json.put("mtp_speedup", BenchJson.number(speedup));
                    samples.put("mtp_speedup", BenchJson.numbers(speedups));
                    mtp = String.format("%.0f%% accepted, %.2fx", acceptedPct, speedup);
                } else {
                    mtp = "n/a";
                }
            }

            // projected media, cold (encoder projection) vs warm (media-cache replay)
            if (mediaPath != null
                    && bench.loaded.model() instanceof Multimodal mm
                    && mm.projector(Media.Image.class).isPresent()) {
                byte[] bytes = Files.readAllBytes(mediaPath);
                var image = ImageCodec.decode(bytes);
                double[] colds = new double[rounds], warms = new double[rounds];
                for (int round = -warmupRounds; round < rounds; round++) {
                    // a fresh key per round: the media cache misses, so "cold" projects again
                    ContentKey key = roundKey(bytes, round + warmupRounds);
                    // a different question after the same image: the prompt cache cannot serve
                    // the second pass from the first (the text differs), only the media cache
                    // can, so warm measures the projector replay and nothing else
                    long coldMedia =
                            promptNanos(
                                    engine, mediaRequest(image, key, gen, "Describe this image."));
                    long warmMedia =
                            promptNanos(
                                    engine,
                                    mediaRequest(image, key, gen, "What is in this picture?"));
                    if (round < 0) continue;
                    colds[round] = coldMedia / 1e6;
                    warms[round] = warmMedia / 1e6;
                }
                media = String.format("%.1f / %.1f", median(colds), median(warms));
                json.put("media_cold_ms", BenchJson.number(median(colds)));
                json.put("media_warm_ms", BenchJson.number(median(warms)));
                samples.put("media_cold_ms", BenchJson.numbers(colds));
                samples.put("media_warm_ms", BenchJson.numbers(warms));
            }
        }
        long peak = peakRssBytes();
        return new CapRow(
                name,
                allocMs,
                ttft,
                cache,
                mtp,
                media,
                peak < 0 ? "n/a" : Long.toString(peak >> 20),
                json);
    }

    /** A content key unique to one round, so the media cache cannot serve it from another. */
    private static ContentKey roundKey(byte[] bytes, int round) {
        byte[] salted = Arrays.copyOf(bytes, bytes.length + 4);
        for (int i = 0; i < 4; i++) salted[bytes.length + i] = (byte) (round >>> (8 * i));
        return ContentKey.sha256(salted);
    }

    private static double median(double[] xs) {
        double[] sorted = xs.clone();
        Arrays.sort(sorted);
        int n = sorted.length;
        return n == 0
                ? Double.NaN
                : n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
    }

    private static CapRow failedCapabilities(String name, RuntimeException failed) {
        long peak = peakRssBytes();
        return new CapRow(
                name,
                "n/a",
                "failed",
                "failed",
                "failed",
                "failed",
                peak < 0 ? "n/a" : Long.toString(peak >> 20),
                Map.of("error", String.valueOf(failed)));
    }

    private static ChatEngine.Completion complete(
            ChatEngine engine, int[] prompt, Sampler sampler, int gen) {
        try (ChatEngine.Prepared prepared =
                ChatEngine.Prepared.raw(prompt, sampler, gen, Duration.ZERO, List.of())) {
            return engine.complete(prepared, ChatEngine.ReplySink.NONE);
        }
    }

    /** Turn-2 prompt: the original prompt, the model's own reply, then a short new delta. */
    private static int[] followUp(int[] prompt, int[] reply, int vocab) {
        int[] out = Arrays.copyOf(prompt, prompt.length + reply.length + 8);
        System.arraycopy(reply, 0, out, prompt.length, reply.length);
        for (int i = prompt.length + reply.length; i < out.length; i++) {
            out[i] = (i * 29 + 7) % vocab;
        }
        return out;
    }

    private static double decodeTps(ChatEngine.Completion c) {
        return c.result().completionTokens() / (c.result().decodeTime().toNanos() / 1e9);
    }

    private static ChatEngine.Completion complete(ChatEngine engine, ChatEngine.Request request) {
        try (ChatEngine.Prepared prepared = engine.prepare(request)) {
            return engine.complete(prepared, ChatEngine.ReplySink.NONE);
        }
    }

    private static ChatEngine.Request textRequest(String question, int gen) {
        return new ChatEngine.Request(
                List.of(new Message(Role.USER, question)),
                List.of(),
                false,
                gen,
                null,
                null,
                Duration.ZERO,
                Sampling.GREEDY,
                null,
                null,
                List.of(),
                Map.of());
    }

    private static ChatEngine.Request mediaRequest(
            Media.Image image, ContentKey contentKey, int gen, String question) {
        return new ChatEngine.Request(
                List.of(
                        new Message(
                                Role.USER,
                                List.of(
                                        new Content.Media(image, contentKey),
                                        new Content.Text(question)))),
                List.of(),
                false,
                gen,
                null,
                null,
                Duration.ZERO,
                Sampling.GREEDY,
                null,
                null,
                List.of(),
                Map.of());
    }

    /** The request's prompt phase through the engine, in nanos (media projection lives there). */
    private static long promptNanos(ChatEngine engine, ChatEngine.Request request) {
        try (ChatEngine.Prepared prepared = engine.prepare(request)) {
            return engine.complete(prepared, ChatEngine.ReplySink.NONE)
                    .result()
                    .promptTime()
                    .toNanos();
        }
    }

    /** Peak resident set (Linux VmHWM); -1 where /proc does not exist. */
    private static long peakRssBytes() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
                if (line.startsWith("VmHWM:")) {
                    return Long.parseLong(line.substring(6).replace("kB", "").trim()) << 10;
                }
            }
        } catch (Exception unreadable) {
            // not Linux, or /proc restricted - reported as n/a
        }
        return -1;
    }

    private record Row(
            String model,
            int threads,
            String test,
            double mean,
            double stddev,
            String kind,
            int tokens,
            int depth,
            int ctx,
            int batch,
            int warmupPasses,
            boolean warmupSettled,
            double[] warmupTps,
            double[] tps) {}

    private static void printTable(List<Row> rows) {
        List<String> ts =
                rows.stream().map(r -> String.format("%.2f ± %.2f", r.mean, r.stddev)).toList();
        int wm =
                Math.max(
                        "model".length(),
                        rows.stream().mapToInt(r -> r.model.length()).max().orElse(0));
        int wt = Math.max(6, rows.stream().mapToInt(r -> r.test.length()).max().orElse(0));
        int ws = Math.max(16, ts.stream().mapToInt(String::length).max().orElse(0));
        String fmt = "| %-" + wm + "s | %7s | %-" + wt + "s | %" + ws + "s |%n";
        System.out.printf(fmt, "model", "threads", "test", "t/s");
        System.out.printf(fmt, "-".repeat(wm), "------:", "-".repeat(wt), "-".repeat(ws - 1) + ":");
        for (int i = 0; i < rows.size(); i++) {
            Row r = rows.get(i);
            System.out.printf(fmt, r.model, r.threads, r.test, ts.get(i));
        }
    }

    private static void printCaps(List<CapRow> rows) {
        String[] headers = {
            "model", "state ms", "ttft ms", "cache hit ms", "mtp", "media cold/warm ms", "peak MB"
        };
        int[] w = new int[headers.length];
        for (int i = 0; i < w.length; i++) w[i] = headers[i].length();
        for (CapRow r : rows) {
            String[] cells = {
                r.model, r.stateAllocMs, r.ttftMs, r.cacheHit, r.mtp, r.media, r.peakRssMb
            };
            for (int i = 0; i < w.length; i++) w[i] = Math.max(w[i], cells[i].length());
        }
        StringBuilder fmt = new StringBuilder();
        for (int width : w) fmt.append("| %-").append(width).append("s ");
        fmt.append("|%n");
        System.out.println();
        System.out.printf(fmt.toString(), (Object[]) headers);
        String[] rule = new String[w.length];
        for (int i = 0; i < w.length; i++) rule[i] = "-".repeat(w[i]);
        System.out.printf(fmt.toString(), (Object[]) rule);
        for (CapRow r : rows)
            System.out.printf(
                    fmt.toString(),
                    r.model,
                    r.stateAllocMs,
                    r.ttftMs,
                    r.cacheHit,
                    r.mtp,
                    r.media,
                    r.peakRssMb);
    }

    private static double mean(double[] a) {
        return Arrays.stream(a).average().orElse(0);
    }

    private static double stddev(double[] a) {
        if (a.length < 2) return 0;
        double m = mean(a), s = 0;
        for (double v : a) s += (v - m) * (v - m);
        return Math.sqrt(s / (a.length - 1));
    }

    private static String name(String path) {
        String f = Path.of(path).getFileName().toString();
        return f.endsWith(".gguf") ? f.substring(0, f.length() - 5) : f;
    }

    /**
     * What decided the numbers, on one line to paste with them: the compiler (a native image, the
     * Graal JIT, or C2 - which runs the Vector API kernels largely de-intrinsified), the jam
     * backends that loaded in the order the matmuls try them, and the thread budget.
     */
    static String header(boolean threadsRequested) {
        String jam = String.join(", ", jamIds());
        return String.format(
                "jinfer-bench %s | runtime: %s | jam: %s | threads: %d (%s)",
                version(),
                runtimeName(),
                jam.isEmpty() ? "none (pure-Java floor)" : jam,
                RuntimeFlags.THREADS,
                threadsRequested ? "requested" : "engine default");
    }

    private static String version() {
        String version = JinferBench.class.getPackage().getImplementationVersion();
        return version == null ? "dev" : version;
    }

    private static String runtimeName() {
        return System.getProperty("org.graalvm.nativeimage.imagecode") != null
                ? "native image"
                : Segments.FAST_VECTOR_JIT
                        ? "GraalVM JIT"
                        : "C2 (Vector API kernels de-intrinsified)";
    }

    /** The jam backends that loaded, in the order the matmuls try them. */
    private static List<String> jamIds() {
        return JAM.providers().stream().map(JAM.Provider::id).toList();
    }

    private static Map<String, Object> runtimeJson(boolean threadsRequested) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("version", version());
        m.put("runtime", runtimeName());
        m.put("java", System.getProperty("java.version", "?"));
        m.put(
                "vm",
                System.getProperty("java.vm.vendor", "?")
                        + " "
                        + System.getProperty("java.vm.name", "?")
                        + " "
                        + System.getProperty("java.vm.version", "?"));
        m.put("jam", new ArrayList<Object>(jamIds()));
        m.put("threads", RuntimeFlags.THREADS);
        m.put("threads_requested", threadsRequested);
        m.put(
                "os",
                System.getProperty("os.name", "?") + " " + System.getProperty("os.version", ""));
        m.put("arch", System.getProperty("os.arch", "?"));
        m.put("cpu", BenchJson.orNull(BenchJson.cpuModel()));
        m.put("processors", Runtime.getRuntime().availableProcessors());
        return m;
    }

    private static Map<String, Object> paramsJson(
            int p,
            int n,
            int depth,
            int reps,
            int warmup,
            boolean noWarmup,
            int ctx,
            boolean capabilities,
            int capWarmup,
            int capReps,
            int checkSteps,
            int checkWarmup) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("n_prompt", p);
        m.put("n_gen", n);
        m.put("n_depth", depth);
        m.put("repetitions", reps);
        m.put("warmup", warmup);
        m.put("no_warmup", noWarmup);
        m.put("ctx", ctx);
        m.put("capabilities", capabilities);
        m.put("capability_warmup", capWarmup);
        m.put("capability_reps", capReps);
        m.put("check_steps", checkSteps);
        m.put("check_warmup", checkWarmup);
        return m;
    }

    /**
     * One model's entry. {@code model_class} is the class that actually runs the forward pass: a
     * Java port, or a StableHLO runner's model when {@code jinfer.hlo.backend} took the load over.
     */
    private static Map<String, Object> modelJson(
            Path path,
            String name,
            BenchModel<?> bench,
            double loadMs,
            Map<String, Object> backend,
            List<Row> rows,
            CapRow cap,
            Map<String, Object> check)
            throws IOException {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("name", name);
        m.put("path", path.toAbsolutePath().toString());
        m.put("file_bytes", Files.size(path));
        m.put("architecture", BenchJson.orNull(architecture(path)));
        m.put("model_class", bench.loaded.model().getClass().getName());
        m.put("decision", bench.decision);
        m.put("load_ms", BenchJson.number(loadMs));
        m.put("backend", backend);
        long peak = peakRssBytes();
        m.put("peak_rss_mb", peak < 0 ? Json.NULL : (Object) (peak >> 20));
        List<Object> tests = new ArrayList<>();
        for (Row r : rows) {
            Map<String, Object> t = new LinkedHashMap<>();
            t.put("test", r.test);
            t.put("kind", r.kind);
            t.put("tokens", r.tokens);
            t.put("depth", r.depth);
            t.put("ctx", r.ctx);
            t.put("batch", r.batch);
            t.put("threads", r.threads);
            t.put("warmup_passes", r.warmupPasses);
            t.put("warmup_settled", r.warmupSettled);
            t.put("warmup_tps", BenchJson.numbers(r.warmupTps));
            t.put("tps", BenchJson.numbers(r.tps));
            t.put("mean_tps", BenchJson.number(r.mean));
            t.put("stddev_tps", BenchJson.number(r.stddev));
            tests.add(t);
        }
        m.put("tests", tests);
        m.put("capabilities", cap == null ? Json.NULL : cap.json);
        m.put("check", check == null ? Json.NULL : check);
        return m;
    }

    /**
     * What computes {@code model}, with an {@code id} to match against {@code --expect-backend}.
     *
     * <p>A model that offers a public {@code backendDescription()} returning a map describes itself
     * (the StableHLO runners' {@code HloLanguageModel}: route {@code hlo}, backend, weights and the
     * export, compile and bind times); its id is {@code hlo-<backend>}. It is looked up by name so
     * this harness needs no dependency on the experimental module. Any other model is a Java port
     * on the jam kernels: id {@code jam-<first provider>}, the backend matmuls try first (the
     * others are fallbacks for shapes it declines, reported as the {@code JAM_DECLINE} perf cliff).
     */
    static Map<String, Object> backendDescription(Object model) {
        Map<String, Object> out = new LinkedHashMap<>();
        try {
            java.lang.reflect.Method describe = model.getClass().getMethod("backendDescription");
            if (describe.invoke(model) instanceof Map<?, ?> described) {
                described.forEach((k, v) -> out.put(String.valueOf(k), v));
                out.put("id", "hlo-" + out.getOrDefault("backend", "unknown"));
                return out;
            }
        } catch (ReflectiveOperationException | RuntimeException notDescribed) {
            // a Java port: described below
        }
        List<String> jam = jamIds();
        out.put("id", jam.isEmpty() ? "java" : "jam-" + jam.get(0));
        out.put("route", "java");
        out.put("jam", new ArrayList<Object>(jam));
        return out;
    }

    /** {@code general.architecture}, or null when the header cannot be read. */
    private static String architecture(Path path) {
        try {
            return GGUF.read(path).getStringOrDefault("general.architecture", null);
        } catch (Exception unreadable) {
            return null;
        }
    }

    private static void usage(PrintStream out) {
        out.println(
                """
                jinfer-bench - llama-bench-parity harness (generic loader)

                usage: jinfer-bench -m <model.gguf> [-m ...] [options]
                  -m, --model <path>      model to benchmark (repeatable; any supported architecture)
                  -p, --n-prompt <N>      prefill tokens (default 512; 0 to skip pp)
                  -n, --n-gen <N>         decode tokens  (default 128; 0 to skip tg)
                  -d, --n-depth <N>       resident prefix tokens, prepared outside timing (default 0)
                  -r, --repetitions <N>   timed reps, >= 1 (default 5)
                  -w, --warmup <N>        min warmup passes; warms adaptively until throughput settles
                                          within 3% over 3 passes, so never fewer than 3 (default 2)
                      --no-warmup         skip warmup runs before benchmarking
                      --no-capabilities   skip engine capability benchmarks
                      --cap-warmup <N>    unrecorded rounds before each capability metric (default 2)
                      --cap-reps <N>      recorded rounds per capability metric, median reported
                                          (default 3)
                      --check <N>         correctness record: greedy N tokens after a fixed text,
                                          ids + top logits + first logits (needs --json; 0 = off)
                      --check-warmup <N>  greedy runs before the recorded one (default 3)
                  -t, --threads <N>       force pp and tg threads (default: engine defaults,
                                          P-cores only on Apple Silicon)
                      --ctx <N>           override context size for both tests
                                          (default per test, as llama-bench: p for pp, n for tg)
                      --media <path>      also benchmark projected-media cold vs warm latency
                                          (needs a vision projector: --with media=<mmproj.gguf>)
                      --with <cap=path>   attach a companion file (repeatable; CLI convention)
                      --quality <ref>     run Quality Suite v2 against a BF16 .safetensors reference
                      --smoke             quality: fixed smoke slice (every 20th conv < 5000 tokens)
                      --quality-role <R>  quality: assistant (default), other, or all
                      --quality-path <P>  quality: decode (default) or prefill
                      --quality-max-context <N>  quality: skip conversations > N tokens (default 5120)
                  -b, --batch <N>         quality: chunk width for prefill / Batch.score (default 512)
                      --quality-boot <B>  quality: conversation bootstrap resamples (default 2000)
                      --quality-dump <f>  quality: write test.bin projection dump
                      --quality-input <f> quality: score an existing test.bin without loading a model
                      --quality-compare <f>  quality: paired A/B comparison against baseline b.bin
                      --quality-json <f>  quality: write JSON report
                      --gate-kld <max>    quality: exit 1 if mean KLD > max
                      --gate-top1 <min>   quality: exit 1 if top-1 agreement in [0, 1] < min
                      --json <file>       also write the run as JSON (every rep, load time, the
                                          model class that ran, backend settings)
                      --expect-backend <id>  exit 3 unless every model runs on <id>: jam-native,
                                          jam-vector, jam-scalar, hlo-xla, hlo-iree, ...\
                """);
    }
}
