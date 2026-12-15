package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.models.gemma4.Gemma4;
import com.qxotic.jinfer.models.qwen3.Qwen3;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Constructor;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import javax.imageio.ImageIO;

/**
 * Checks an exported package ({@link HloExportTool}) against the Java model it came from:
 *
 * <pre>
 * HloCheckTool PACKAGE MODEL.gguf [--backend xla|iree|interpreter|none]
 *              [--prompt TEXT | --prompt-ids I,J,...] [--steps 16] [--min-agree 0.9] [--media N]
 *              [--write DIR] [--python-logits FILE] [--speculate D] [--mtp MTP.gguf]
 * </pre>
 *
 * The Java model reads the encoded prompt as one batch, then {@code steps} of its own greedy tokens
 * one at a time (teacher forcing); the package, opened on {@code backend} with the GGUF's weights
 * and no model code ({@link HloPackages#open}), reads the same batches. Per batch it prints both
 * top-1 tokens and the max |Δlogit|; the exit status is 0 when the top-1 tokens agree on at least
 * {@code min-agree} of the batches, 1 otherwise.
 *
 * <p>{@code --write DIR}: {@code feed.txt} (the batches as {@code --feed} arguments of {@code
 * tools/run_package.py}) and {@code java-logits.f32} (each batch's last-row logits, f32 little
 * endian, what {@code run_package.py --logits} writes), and with a backend {@code
 * BACKEND-logits.f32}, the package's in the same layout. {@code --python-logits FILE}: compares
 * such a file with the Java model as well (agreement and max |Δ| reported the same way). {@code
 * --backend none}: only the Java side (to write the files). {@code --media N}: after the prompt, N
 * seeded random rows ({@link #mediaRows}) as one bidirectional {@code Batch.embeddings} block on
 * both sides, so the package's {@code embed_N} entries are compared too. A port that refuses
 * embedding rows without a media tower (LFM2, Gemma 4: "no media encoder loaded") needs one on the
 * Java side: {@code --media N --mmproj MMPROJ.gguf} loads the model with that mmproj as its {@code
 * media} companion (the tower itself is not run: the rows are given); without {@code --mmproj},
 * Gemma 4 gets a stand-in tower ({@link #withMediaStandIn}).
 *
 * <p>{@code --write-state}, with {@code --write DIR}: after the prompt, each side's checkpoint
 * ({@code java-state.bin}, {@code BACKEND-state.bin}) in the Java codec's layout, for a per-layer
 * comparison of the caches and recurrent states ({@code tools/compare_state.py}).
 *
 * <p>{@code --java-chunk N}: the Java model reads the prompt in chunks of {@code N} rows; default
 * the package's largest forward entry ({@link #prefillRows}), i.e. the chunks the package reads,
 * and {@code 0} for one batch. The Java model attends its current batch's K/V in f32 and earlier
 * positions from the f16 cache, so a prompt longer than the package's prefill read in one Java
 * batch differs from the package by up to ~1.5 in the logits (Mellum, 1564 tokens).
 *
 * <p>{@code --speculate D}, for a package with draft and score entries ({@code --draft} at export):
 * after the batches, greedy speculative decoding of {@code steps} tokens after the prompt, through
 * the package's {@code draft_D} / {@code score_T} entries ({@link HloLanguageModel#speculate}) and,
 * when the Java model has a draft head, through its own loop ({@link SpeculativeDecoding}). Fails
 * when a token emitted by the package is not its own greedy token (the audit tap), or when the
 * package accepts no draft while the Java model accepts some (a wrong draft head). Its tokens are
 * also compared with the Java model's plain greedy tokens (reported only: verify rows are a batch,
 * so a near tie may flip). {@code --mtp MTP.gguf}: the draft block of a model that ships it apart
 * (Qwen4), loaded on both sides (the Java model's {@code speculation} companion, the package's
 * {@code mtp:} slots); needed to open a package exported with {@code --mtp}.
 *
 * <p>Vision mode, {@code --mmproj MMPROJ.gguf} with {@code PACKAGE} a vision package ({@code
 * NAME.vision/}): the package's {@code vision_N} entries, run on {@code backend} with the mmproj's
 * tensors and the host preprocessing of {@link HloQwen35Vision} / {@link HloGemma4Vision}, against
 * the port's Java tower (the model loaded with the mmproj as its {@code media} companion). Each
 * {@code --image} (a file ImageIO reads, or {@code WxH} for a synthetic image; default {@value
 * #DEFAULT_IMAGES}) is encoded by both; the exit status is 0 when every image's max |Δ| is within
 * {@code tolerance} (default 2e-3 for f32 weights, 2e-2 otherwise) of its largest |value|. The
 * weight type comes from the package key when this code would write the same one, else from the
 * package's {@code export.json} ({@code visionWeights}).
 */
public final class HloCheckTool {

    private HloCheckTool() {}

    static final String USAGE =
            """
            usage: HloCheckTool PACKAGE MODEL.gguf [--backend xla|iree|interpreter|none]
                     [--prompt TEXT | --prompt-ids 1,2,3] [--steps 16] [--min-agree 0.9]
                     [--media N [--mmproj MMPROJ.gguf]] [--write DIR] [--python-logits FILE]
                     [--speculate D [--mtp MTP.gguf]] [--java-chunk N] [--write-state]
                   HloCheckTool PACKAGE.vision MODEL.gguf --mmproj MMPROJ.gguf
                     [--backend xla|iree|interpreter] [--image FILE|WxH]... [--tolerance T]\
            """;

    /**
     * The most token rows one forward entry reads: the chunks the package splits a long prompt
     * into, hence the Java side's default {@code --java-chunk}.
     */
    static int prefillRows(ProgramManifest manifest) {
        return manifest.entryPoints().stream()
                .filter(e -> e.kind() == EntryPoint.Kind.FORWARD)
                .mapToInt(EntryPoint::rows)
                .max()
                .orElse(0);
    }

    /** The images of the vision mode when none is given. */
    static final String DEFAULT_IMAGES = "112x112, 160x96, 448x320";

    public static void main(String[] argv) throws Exception {
        System.exit(run(argv, System.out, System.err));
    }

    /** Agreement of one comparison. */
    public record Agreement(int batches, int agree, double maxDiff) {
        double fraction() {
            return batches == 0 ? 0 : agree / (double) batches;
        }
    }

    public static int run(String[] argv, PrintStream out, PrintStream err) throws Exception {
        return run(argv, out, err, null);
    }

    /** {@link #run(String[], PrintStream, PrintStream)} with the port given {@code tokenizer}. */
    static int run(String[] argv, PrintStream out, PrintStream err, Tokenizer tokenizer)
            throws Exception {
        if (argv.length == 0 || argv[0].equals("--help") || argv[0].equals("-h")) {
            out.println(USAGE);
            return argv.length == 0 ? 2 : 0;
        }
        Path pkgDir = null, gguf = null, write = null, pythonLogits = null, mmproj = null;
        Path mtp = null;
        List<String> images = new ArrayList<>();
        double tolerance = Double.NaN;
        // speculate -1: no --speculate; javaChunk -1: the package's prefill size, 0: one batch
        int media = 0, speculate = -1, javaChunk = -1;
        String backend = "xla", prompt = "The three primary colors are red,";
        int[] promptIds = null;
        int steps = 16;
        double minAgree = 0.9;
        boolean writeState = false;
        try {
            for (int i = 0; i < argv.length; i++) {
                String a = argv[i];
                switch (a) {
                    case "--backend" -> backend = argv[++i];
                    case "--prompt" -> prompt = argv[++i];
                    case "--prompt-ids" ->
                            promptIds =
                                    java.util.Arrays.stream(argv[++i].split(","))
                                            .mapToInt(t -> Integer.parseInt(t.trim()))
                                            .toArray();
                    case "--steps" -> steps = Integer.parseInt(argv[++i]);
                    case "--min-agree" -> minAgree = Double.parseDouble(argv[++i]);
                    case "--write" -> write = Path.of(argv[++i]);
                    case "--python-logits" -> pythonLogits = Path.of(argv[++i]);
                    case "--mmproj" -> mmproj = Path.of(argv[++i]);
                    case "--mtp" -> mtp = Path.of(argv[++i]);
                    case "--image" -> images.add(argv[++i]);
                    case "--tolerance" -> tolerance = Double.parseDouble(argv[++i]);
                    case "--media" -> media = Integer.parseInt(argv[++i]);
                    case "--speculate" -> speculate = Integer.parseInt(argv[++i]);
                    case "--java-chunk" -> javaChunk = Integer.parseInt(argv[++i]);
                    case "--write-state" -> writeState = true;
                    default -> {
                        if (a.startsWith("-")) {
                            throw new IllegalArgumentException("unexpected argument " + a);
                        } else if (pkgDir == null) {
                            pkgDir = Path.of(a);
                        } else if (gguf == null) {
                            gguf = Path.of(a);
                        } else {
                            throw new IllegalArgumentException("unexpected argument " + a);
                        }
                    }
                }
            }
            if (pkgDir == null || gguf == null) {
                throw new IllegalArgumentException("needs PACKAGE and MODEL.gguf");
            }
            if (media < 0) {
                throw new IllegalArgumentException("--media " + media);
            }
            if (writeState && write == null) {
                throw new IllegalArgumentException("--write-state needs --write DIR");
            }
            if (media > 0 && (write != null || pythonLogits != null)) {
                throw new IllegalArgumentException(
                        "--media: no --write / --python-logits (feed.txt has no rows)");
            }
            if (media > 0 && (!images.isEmpty() || !Double.isNaN(tolerance))) {
                throw new IllegalArgumentException(
                        "--media: no --image / --tolerance (vision mode options)");
            }
            if (speculate != -1
                    && (speculate < 1
                            || speculate > 8
                            || media > 0
                            || mmproj != null
                            || backend.equals("none"))) {
                throw new IllegalArgumentException(
                        "--speculate D: D in 1..8, with a backend, no --media or --mmproj");
            }
            if (mmproj == null && (!images.isEmpty() || !Double.isNaN(tolerance))) {
                throw new IllegalArgumentException("--image and --tolerance need --mmproj");
            }
            if (mmproj != null && media == 0 && backend.equals("none")) {
                throw new IllegalArgumentException("--mmproj needs a backend");
            }
            for (String image : images) {
                if (size(image) == null && !Files.isRegularFile(Path.of(image))) {
                    throw new IllegalArgumentException("--image " + image + ": no such file");
                }
            }
        } catch (RuntimeException e) {
            err.println("HloCheckTool: " + e.getMessage());
            err.println(USAGE);
            return 2;
        }
        if (mmproj != null && media == 0) {
            if (images.isEmpty()) {
                images = List.of(DEFAULT_IMAGES.split(", "));
            }
            try (Arena arena = Arena.ofShared()) {
                MediaProjector<Media.Image> java = javaTower(gguf, mmproj, arena);
                return checkVision(
                                ProgramPackage.read(pkgDir),
                                recordedVisionWeights(pkgDir),
                                mmproj,
                                java,
                                backend,
                                images,
                                tolerance,
                                out,
                                arena)
                        ? 0
                        : 1;
            }
        }
        ProgramPackage pkg = ProgramPackage.read(pkgDir);
        int ctx = pkg.model().manifest().contextCapacity();
        if (javaChunk < 0) {
            javaChunk = prefillRows(pkg.model().manifest());
        }

        List<int[]> batches = new ArrayList<>();
        List<float[]> java = new ArrayList<>();
        List<float[]> hlo = new ArrayList<>();
        boolean speculative = true;
        RssSampler rss = new RssSampler();
        rss.start();
        try (Arena arena = Arena.ofShared()) {
            rss.phase("java");
            Loaded loaded = load(gguf, arena, tokenizer, media > 0 ? mmproj : null, mtp);
            if (media > 0 && mmproj == null) {
                loaded = withMediaStandIn(loaded);
            }
            int[] encoded =
                    promptIds != null ? promptIds : loaded.tokenizer().encodeToArray(prompt);
            if (encoded.length + media + steps > ctx) {
                throw new IllegalArgumentException(
                        "prompt + media + steps "
                                + (encoded.length + media + steps)
                                + " > context "
                                + ctx);
            }
            int batchCapacity = Math.max(32, Math.max(encoded.length, media));
            // batch 1 is the media rows (its int[] only gives the row count)
            MemoryView<MemorySegment> rows =
                    media == 0 ? null : mediaRows(arena, media, loaded.dim());
            int total = steps + 1 + (media > 0 ? 1 : 0);
            batches.add(encoded);
            long t0 = System.nanoTime();
            try (ContextState s = loaded.model().newState(ctx, batchCapacity)) {
                for (int i = 0; i < total; i++) {
                    int[] b = batches.get(i);
                    if (i == 0 && javaChunk > 0) {
                        for (int from = 0; from < b.length; from += javaChunk) {
                            ingest(
                                    loaded.model(),
                                    s,
                                    Arrays.copyOfRange(
                                            b, from, Math.min(b.length, from + javaChunk)),
                                    null);
                        }
                    } else {
                        ingest(loaded.model(), s, b, i == 1 ? rows : null);
                    }
                    if (i == 0 && writeState) {
                        writeState(loaded.model(), s, write.resolve("java-state.bin"));
                    }
                    float[] l = logits(loaded.model(), s);
                    java.add(l);
                    if (i + 1 < total) {
                        batches.add(i == 0 && media > 0 ? new int[media] : new int[] {argmax(l)});
                    }
                }
            }
            long t1 = System.nanoTime();
            out.printf(
                    Locale.ROOT,
                    "java: %d batches (prompt %d tokens) in %.1f s%n",
                    batches.size(),
                    encoded.length,
                    (t1 - t0) / 1e9);
            out.println("  " + rss.end());
            if (!backend.equals("none")) {
                rss.phase(backend);
                HloLanguageModel<HloPackages.PackagedConfiguration> m =
                        HloPackages.open(pkgDir, gguf, mtp, backend, arena);
                long t2 = System.nanoTime();
                try (ContextState s = m.newState(ctx, batchCapacity)) {
                    for (int i = 0; i < batches.size(); i++) {
                        ingest(m, s, batches.get(i), i == 1 ? rows : null);
                        if (i == 0 && writeState) {
                            writeState(m, s, write.resolve(backend + "-state.bin"));
                        }
                        hlo.add(logits(m, s));
                    }
                }
                long t3 = System.nanoTime();
                out.printf(
                        Locale.ROOT,
                        "%s: opened in %.1f s (%s), %d batches in %.1f s%n",
                        backend,
                        (t2 - t1) / 1e9,
                        m.runner().compileSummary(),
                        batches.size(),
                        (t3 - t2) / 1e9);
                out.println("  " + rss.end());
                if (speculate > 0) {
                    int[] greedy = new int[steps];
                    for (int i = 0; i < steps; i++) {
                        greedy[i] = argmax(java.get(i));
                    }
                    speculative =
                            checkSpeculation(
                                    loaded.model(),
                                    m,
                                    encoded,
                                    greedy,
                                    speculate,
                                    ctx,
                                    batchCapacity,
                                    backend,
                                    out);
                }
            }
            if (write != null) {
                Files.createDirectories(write);
                Files.writeString(
                        write.resolve("feed.txt"),
                        batches.stream()
                                        .map(
                                                b ->
                                                        "--feed "
                                                                + IntStream.of(b)
                                                                        .mapToObj(String::valueOf)
                                                                        .collect(
                                                                                Collectors.joining(
                                                                                        ",")))
                                        .collect(Collectors.joining("\n"))
                                + "\n");
                writeLogits(write.resolve("java-logits.f32"), java);
                out.println("wrote " + write.resolve("feed.txt") + ", java-logits.f32");
                if (!hlo.isEmpty()) { // the package's, for offline comparisons with a third side
                    writeLogits(write.resolve(backend + "-logits.f32"), hlo);
                    out.println("wrote " + write.resolve(backend + "-logits.f32"));
                }
            }
        } finally {
            rss.stopSampling();
        }
        boolean ok = speculative;
        if (!hlo.isEmpty()) {
            Agreement a = compare(java, hlo, batches, out, backend);
            ok &= a.fraction() >= minAgree;
        }
        if (pythonLogits != null) {
            List<float[]> py = readLogits(pythonLogits, java.get(0).length);
            if (py.size() != java.size()) {
                err.printf("python logits: %d batches, expected %d%n", py.size(), java.size());
                return 1;
            }
            Agreement a = compare(java, py, batches, out, "python");
            ok &= a.fraction() >= minAgree;
        }
        return ok ? 0 : 1;
    }

    /**
     * Greedy speculative decoding of {@code greedy.length} tokens after {@code prompt}: the package
     * {@code hlo} through its draft and score entries, and the Java model when it has a draft head.
     * {@code greedy}: the Java model's plain greedy tokens after the prompt. True when every token
     * the package emits is its own greedy token, and it accepts drafts when the Java model does.
     */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public static boolean checkSpeculation(
            LanguageModel<?, ?, ?> javaModel,
            HloLanguageModel<?> hlo,
            int[] prompt,
            int[] greedy,
            int depth,
            int ctx,
            int batchCapacity,
            String backend,
            PrintStream out) {
        if (!hlo.speculationReady()) {
            out.println(
                    "speculate: the package has no draft entries, score entries or checkpoints"
                            + " (export with --draft D)");
            return false;
        }
        Constraints limit = new Constraints(greedy.length, Duration.ZERO, Set.of());
        SpeculationResult java = null;
        long t0 = System.nanoTime();
        if (javaModel instanceof SpeculativeDecoding<?> sd && sd.speculationReady()) {
            try (ContextState s = javaModel.newState(ctx, batchCapacity)) {
                ingest(javaModel, s, prompt, null);
                java =
                        ((SpeculativeDecoding) sd)
                                .speculate(s, Sampler.ARGMAX, limit, depth, null, null);
            }
        }
        long t1 = System.nanoTime();
        int[] violations = {0};
        SpeculationResult actual;
        try (HloLanguageModel.State s = hlo.newState(ctx, batchCapacity)) {
            hlo.ingest(s, Batch.prefill(prompt));
            actual =
                    hlo.speculate(
                            s,
                            Sampler.ARGMAX,
                            limit,
                            depth,
                            null,
                            (token, argmax) -> violations[0] += token == argmax ? 0 : 1);
        }
        long t2 = System.nanoTime();
        int[] a = actual.emitted().toArray();
        out.printf(
                Locale.ROOT,
                "speculate %d on %s: %d tokens, drafted %d, accepted %d (%.0f%%), %d calls, %.1f s;"
                        + " tokens not its own greedy token: %d%n",
                depth,
                backend,
                a.length,
                actual.drafted(),
                actual.accepted(),
                percent(actual.accepted(), actual.drafted()),
                actual.forwards(),
                (t2 - t1) / 1e9,
                violations[0]);
        out.printf(
                Locale.ROOT,
                "  same tokens as java plain greedy: %d/%d%n",
                samePrefix(a, greedy),
                greedy.length);
        boolean ok = violations[0] == 0;
        if (java == null) {
            out.println("  java: no draft head (the speculative loop is not compared)");
        } else {
            int[] e = java.emitted().toArray();
            out.printf(
                    Locale.ROOT,
                    "  java speculate: drafted %d, accepted %d (%.0f%%), %d calls, %.1f s; same"
                            + " tokens as the package: %d/%d%n",
                    java.drafted(),
                    java.accepted(),
                    percent(java.accepted(), java.drafted()),
                    java.forwards(),
                    (t1 - t0) / 1e9,
                    samePrefix(a, e),
                    e.length);
            if (java.accepted() > 0 && actual.accepted() == 0) {
                out.println("  the package accepts no draft, the Java model does: draft head");
                ok = false;
            }
        }
        return ok;
    }

    private static double percent(int part, int whole) {
        return whole == 0 ? 0 : 100.0 * part / whole;
    }

    private static int samePrefix(int[] a, int[] b) {
        int n = 0;
        while (n < Math.min(a.length, b.length) && a[n] == b[n]) {
            n++;
        }
        return n;
    }

    private static Agreement compare(
            List<float[]> java,
            List<float[]> other,
            List<int[]> batches,
            PrintStream out,
            String what) {
        int agree = 0;
        double max = 0;
        for (int i = 0; i < java.size(); i++) {
            float[] a = java.get(i), b = other.get(i);
            double d = 0;
            for (int v = 0; v < a.length; v++) {
                d = Math.max(d, Math.abs(a[v] - b[v]));
            }
            max = Math.max(max, d);
            int ta = argmax(a), tb = argmax(b);
            agree += ta == tb ? 1 : 0;
            out.printf(
                    Locale.ROOT,
                    "  %s batch %2d (%3d rows): java %6d, %s %6d%s, max |Δ| %.4f%n",
                    what,
                    i,
                    batches.get(i).length,
                    ta,
                    what,
                    tb,
                    ta == tb ? "" : " DIFFERS",
                    d);
        }
        Agreement r = new Agreement(java.size(), agree, max);
        out.printf(
                Locale.ROOT,
                "%s vs java: top-1 %d/%d, max |Δlogit| %.4f%n",
                what,
                agree,
                java.size(),
                max);
        return r;
    }

    /**
     * Compares the vision package {@code pkg} of {@code mmproj}, run on {@code backend}, with the
     * Java tower {@code java} on each of {@code images} ({@code WxH} or an image file); {@code
     * tolerance}: max |Δ| relative to the largest |value|, NaN for the default of the package's
     * weight type. True when every image is within it.
     */
    public static boolean checkVision(
            ProgramPackage pkg,
            Path mmproj,
            MediaProjector<Media.Image> java,
            String backend,
            List<String> images,
            double tolerance,
            PrintStream out,
            Arena arena)
            throws IOException {
        return checkVision(pkg, null, mmproj, java, backend, images, tolerance, out, arena);
    }

    /**
     * The vision weight type {@code HloExportTool} recorded in {@code dir/export.json} ({@code
     * visionWeights}), or null (no such file or field).
     */
    static String recordedVisionWeights(Path dir) throws IOException {
        Path json = dir.resolve("export.json");
        if (!Files.isRegularFile(json)) {
            return null;
        }
        java.util.regex.Matcher m =
                java.util.regex.Pattern.compile("\"visionWeights\"\\s*:\\s*\"(\\w+)\"")
                        .matcher(Files.readString(json));
        return m.find() ? m.group(1) : null;
    }

    /**
     * As {@link #checkVision(ProgramPackage, Path, MediaProjector, String, List, double,
     * PrintStream, Arena)}; {@code recorded}: the weight type the export recorded (null: none),
     * used when the key matches no weight type, as it does after any rebuild of the code.
     */
    static boolean checkVision(
            ProgramPackage pkg,
            String recorded,
            Path mmproj,
            MediaProjector<Media.Image> java,
            String backend,
            List<String> images,
            double tolerance,
            PrintStream out,
            Arena arena)
            throws IOException {
        int[] patches =
                pkg.model().manifest().entries(EntryPoint.Kind.VISION).stream()
                        .mapToInt(EntryPoint::rows)
                        .sorted()
                        .toArray();
        if (patches.length == 0) {
            throw new IllegalArgumentException("the package has no vision entries");
        }
        GGUF gguf;
        Map<String, MemoryView<MemorySegment>> raw;
        try (FileChannel channel = FileChannel.open(mmproj, StandardOpenOption.READ)) {
            gguf = ModelLoader.readGguf(channel, mmproj.toString());
            raw = ModelLoader.loadTensors(channel, gguf, arena);
        }
        // the package's weight type, from its key (code hashes included: a package written by
        // other code matches none)
        String weights = null;
        for (String w : new String[] {"f32", "f16", "bf16"}) {
            if (HloPackages.visionKey(gguf, raw, patches, HloVision.weightType(w))
                    .equals(pkg.key())) {
                weights = w;
            }
        }
        out.printf(
                "vision package %s: entries %s, %s%n",
                HloVision.projectorType(gguf),
                Arrays.toString(patches),
                weights == null
                        ? "key differs from this mmproj's export by this code (other mmproj, or"
                                + " other code)"
                        : "key matches this mmproj, weights " + weights);
        if (weights == null && recorded != null) {
            weights = recorded;
            out.printf("  export.json: weights %s%n", weights);
        }
        if (Double.isNaN(tolerance)) {
            tolerance = "f32".equals(weights) ? 2e-3 : 2e-2;
        }
        // the exporter's config (from the mmproj), and the patch kernels re-viewed [out, in]
        Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>(raw);
        HloVision.Exported e =
                HloVision.export(gguf, tensors, mmproj, patches, HloVision.weightType("f32"));
        long t0 = System.nanoTime();
        HloRunner runner = HloVision.open(pkg.model(), tensors, backend, arena);
        MediaProjector<Media.Image> hlo = HloVision.projector(java, runner, gguf, e.config());
        out.printf(
                Locale.ROOT,
                "%s: opened in %.1f s (%s)%n",
                backend,
                (System.nanoTime() - t0) / 1e9,
                runner.compileSummary());
        boolean ok = true;
        for (String spec : images) {
            Media.Image image = image(spec);
            int rows;
            long a, b;
            float[] expected, actual;
            try {
                rows = java.positions(image);
                a = System.nanoTime();
                expected = project(java, image);
                b = System.nanoTime();
            } catch (IllegalArgumentException refused) {
                out.printf(
                        "  %s (%dx%d): refused by the Java tower, skipped: %s%n",
                        spec, image.width(), image.height(), refused.getMessage());
                continue;
            }
            try {
                actual = project(hlo, image);
            } catch (IllegalArgumentException | IllegalStateException refused) {
                out.printf(
                        "  %s (%dx%d): %d rows, refused by the package: %s%n",
                        spec, image.width(), image.height(), rows, refused.getMessage());
                ok = false;
                continue;
            }
            long c = System.nanoTime();
            double worst = 0, scale = 0;
            for (int i = 0; i < expected.length; i++) {
                worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
                scale = Math.max(scale, Math.abs(expected[i]));
            }
            boolean pass = expected.length == actual.length && worst <= tolerance * scale;
            ok &= pass;
            out.printf(
                    Locale.ROOT,
                    "  %s (%dx%d): %d rows, max |Δ| %.2e of max |value| %.2f (%.1e)%s, java %.2f s,"
                            + " %s %.2f s%n",
                    spec,
                    image.width(),
                    image.height(),
                    rows,
                    worst,
                    scale,
                    scale == 0 ? 0 : worst / scale,
                    pass ? "" : " FAILS " + tolerance,
                    (b - a) / 1e9,
                    backend,
                    (c - b) / 1e9);
        }
        return ok;
    }

    /** The port's Java image tower: {@code model} loaded with {@code mmproj} as its media. */
    static MediaProjector<Media.Image> javaTower(Path model, Path mmproj, Arena arena)
            throws IOException {
        try (FileChannel channel = FileChannel.open(model, StandardOpenOption.READ)) {
            GGUF g = ModelLoader.readGguf(channel, model.getFileName().toString());
            LoadedModel<?> l =
                    HloModelProvider.port(g.getString("general.architecture"))
                            .loadLanguage(g, model, arena, Map.of("media", mmproj), null);
            if (!(l.model() instanceof Multimodal media)) {
                throw new IllegalArgumentException(model.getFileName() + ": not multimodal");
            }
            return media.projector(Media.Image.class)
                    .orElseThrow(
                            () ->
                                    new IllegalArgumentException(
                                            model.getFileName() + ": no image projector"));
        }
    }

    /** All rows of {@code image} as one chunk. */
    static float[] project(MediaProjector<Media.Image> p, Media.Image image) {
        float[][] rows = new float[1][];
        p.project(
                image,
                p.positions(image),
                v -> {
                    if (rows[0] != null) {
                        throw new IllegalStateException("more than one chunk");
                    }
                    rows[0] =
                            Views.toFloatArray(
                                    Views.castToSegmentBacked((MemoryView<?>) v, "rows"), "rows");
                });
        return rows[0];
    }

    /** {@code WxH} as {@code [W, H]}, else null. */
    static int[] size(String spec) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("(\\d+)x(\\d+)").matcher(spec);
        return m.matches()
                ? new int[] {Integer.parseInt(m.group(1)), Integer.parseInt(m.group(2))}
                : null;
    }

    /** {@code WxH}: coloured quadrants and a diagonal stripe; else an image file, RGB in [0, 1]. */
    static Media.Image image(String spec) throws IOException {
        int[] size = size(spec);
        if (size != null) {
            int width = size[0], height = size[1];
            float[] pixels = new float[width * height * 3];
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    int i = (y * width + x) * 3;
                    boolean stripe = Math.abs(x - y) < 6;
                    pixels[i] = stripe ? 1f : (x < width / 2 ? 0.9f : 0.1f);
                    pixels[i + 1] = stripe ? 1f : (y < height / 2 ? 0.8f : 0.2f);
                    pixels[i + 2] = stripe ? 1f : ((x + y) % 32) / 31f;
                }
            }
            return new Media.Image(pixels, height, width, 3);
        }
        BufferedImage img = ImageIO.read(Path.of(spec).toFile());
        if (img == null) {
            throw new IOException(spec + ": not an image ImageIO reads");
        }
        int width = img.getWidth(), height = img.getHeight();
        float[] pixels = new float[width * height * 3];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int rgb = img.getRGB(x, y), i = (y * width + x) * 3;
                pixels[i] = ((rgb >> 16) & 0xff) / 255f;
                pixels[i + 1] = ((rgb >> 8) & 0xff) / 255f;
                pixels[i + 2] = (rgb & 0xff) / 255f;
            }
        }
        return new Media.Image(pixels, height, width, 3);
    }

    /** The Java model and its tokenizer, as the port loads them. */
    record Loaded(LanguageModel<?, ?, ?> model, Tokenizer tokenizer, int dim) {}

    static Loaded load(Path gguf, Arena arena, Tokenizer tokenizer) throws IOException {
        return load(gguf, arena, tokenizer, null);
    }

    /**
     * {@link #load(Path, Arena, Tokenizer)} with {@code mmproj} (if not null) as the media
     * companion.
     */
    static Loaded load(Path gguf, Arena arena, Tokenizer tokenizer, Path mmproj)
            throws IOException {
        return load(gguf, arena, tokenizer, mmproj, null);
    }

    /**
     * {@link #load(Path, Arena, Tokenizer, Path)} with {@code mtp} (if not null) as the {@code
     * speculation} companion (Qwen4's draft block).
     */
    static Loaded load(Path gguf, Arena arena, Tokenizer tokenizer, Path mmproj, Path mtp)
            throws IOException {
        Map<String, Path> companions = new java.util.HashMap<>();
        if (mmproj != null) {
            companions.put("media", mmproj);
        }
        if (mtp != null) {
            companions.put("speculation", mtp);
        }
        try (FileChannel channel = FileChannel.open(gguf, StandardOpenOption.READ)) {
            GGUF g = ModelLoader.readGguf(channel, gguf.getFileName().toString());
            String arch = g.getString("general.architecture");
            if (arch.equals("qwen3") && companions.isEmpty()) {
                Qwen3 m = Qwen3.loadModel(gguf, g, arena, tokenizer);
                return new Loaded(m, m.tokenizer(), dim(g, arch));
            }
            LoadedModel<?> l =
                    HloModelProvider.port(arch)
                            .loadLanguage(g, gguf, arena, Map.copyOf(companions), tokenizer);
            return new Loaded(l.model(), l.tokenizer(), dim(g, arch));
        }
    }

    /**
     * {@code loaded} itself, except for a Gemma 4 without media towers: the same model (same
     * configuration and weights, {@code loaded}'s tokenizer, whose {@code <pad>} the media rows'
     * per-layer inputs use) with a stand-in image tower that throws if used. {@code Gemma4.forward}
     * refuses embedding rows without a tower ("no media encoder loaded"), although its embedding
     * path never calls the tower: rows in, logits out. The port has no public way to attach one
     * without an mmproj, so this uses the private constructor, as {@code Gemma4HloMediaTest} does.
     */
    static Loaded withMediaStandIn(Loaded loaded) {
        if (!(loaded.model() instanceof Gemma4 g)) {
            return loaded;
        }
        MediaProjector<Media.Image> tower =
                new MediaProjector<>() {
                    @Override
                    public int positions(Media.Image media) {
                        throw new UnsupportedOperationException("stand-in tower (HloCheckTool)");
                    }

                    @Override
                    public void project(
                            Media.Image media, int maxChunkSize, Consumer<MemoryView<?>> sink) {
                        throw new UnsupportedOperationException("stand-in tower (HloCheckTool)");
                    }
                };
        try {
            for (Constructor<?> c : Gemma4.class.getDeclaredConstructors()) {
                Class<?>[] p = c.getParameterTypes();
                if (p.length == 5 && p[3] == Gemma4.Towers.class) {
                    c.setAccessible(true);
                    Gemma4 m =
                            (Gemma4)
                                    c.newInstance(
                                            g.configuration(),
                                            loaded.tokenizer(),
                                            g.weights(),
                                            new Gemma4.Towers(tower, null),
                                            null);
                    return new Loaded(m, loaded.tokenizer(), loaded.dim());
                }
            }
        } catch (ReflectiveOperationException | RuntimeException e) {
            throw new IllegalStateException("cannot attach a stand-in tower to Gemma4", e);
        }
        throw new IllegalStateException(
                "Gemma4 has no (configuration, ..., towers, mtp) constructor");
    }

    /**
     * Ingests the tokens {@code b}, or, when {@code rows} is given, those {@code b.length} media
     * rows as one bidirectional block.
     */
    @SuppressWarnings("unchecked")
    private static void ingest(
            LanguageModel<?, ?, ?> m, ContextState s, int[] b, MemoryView<MemorySegment> rows) {
        ((LanguageModel<?, ?, ContextState>) m)
                .ingest(
                        s,
                        rows != null
                                ? Batch.embeddings(rows, b.length)
                                : b.length == 1 ? Batch.step(b[0]) : Batch.prefill(b));
    }

    /** {@code count} rows of width {@code dim}: N(0, 1/4), seeded, as a projector's output. */
    static MemoryView<MemorySegment> mediaRows(Arena arena, int count, int dim) {
        if (dim <= 0) {
            throw new IllegalArgumentException("the GGUF gives no embedding_length");
        }
        java.util.Random r = new java.util.Random(11);
        float[] v = new float[count * dim];
        for (int i = 0; i < v.length; i++) {
            v[i] = (float) (r.nextGaussian() * 0.5);
        }
        MemoryView<MemorySegment> view =
                Views.allocateF32(MemoryAllocators.ofArena(arena), count, dim);
        Views.copyFromArray(view, 0, v, 0, v.length, "rows");
        return view;
    }

    private static int dim(GGUF g, String arch) {
        return g.getValueOrDefault(int.class, arch + ".embedding_length", 0);
    }

    /**
     * {@code --write-state}: the model's checkpoint of {@code [0, position)} ({@code
     * ContextModel.checkpointCodec}), the same byte layout on both sides, so each layer's caches
     * and recurrent state can be compared after the prompt ({@code tools/compare_state.py}).
     */
    @SuppressWarnings("unchecked")
    private static float[] logits(LanguageModel<?, ?, ?> m, ContextState s) {
        return Views.toFloatArray(
                (MemoryView<MemorySegment>) ((LanguageModel<?, ?, ContextState>) m).logits(s, 0),
                "logits");
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static void writeState(LanguageModel<?, ?, ?> m, ContextState s, Path file)
            throws IOException {
        com.qxotic.jinfer.CheckpointCodec codec =
                m.checkpointCodec()
                        .orElseThrow(() -> new IllegalStateException("no checkpoint codec"));
        Files.createDirectories(file.getParent());
        try (Arena a = Arena.ofConfined();
                FileChannel ch =
                        FileChannel.open(
                                file,
                                StandardOpenOption.CREATE,
                                StandardOpenOption.WRITE,
                                StandardOpenOption.TRUNCATE_EXISTING)) {
            MemorySegment blob = a.allocate(codec.byteSize(s.position()), 8);
            codec.capture(s, 0, s.position(), blob);
            ByteBuffer b = blob.asByteBuffer();
            while (b.hasRemaining()) {
                ch.write(b);
            }
        }
    }

    static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }

    private static void writeLogits(Path file, List<float[]> rows) throws IOException {
        int n = rows.get(0).length;
        ByteBuffer b = ByteBuffer.allocate(rows.size() * n * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float[] r : rows) {
            for (float f : r) {
                b.putFloat(f);
            }
        }
        Files.write(file, b.array());
    }

    private static List<float[]> readLogits(Path file, int vocab) throws IOException {
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        List<float[]> out = new ArrayList<>();
        while (b.remaining() >= vocab * 4) {
            float[] r = new float[vocab];
            for (int i = 0; i < vocab; i++) {
                r[i] = b.getFloat();
            }
            out.add(r);
        }
        return out;
    }
}
