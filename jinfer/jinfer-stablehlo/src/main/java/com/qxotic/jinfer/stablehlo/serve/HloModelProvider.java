package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaClientOptions;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.ServiceLoader;
import java.util.Set;

/**
 * Opt-in {@link ModelProvider}: serves the supported architectures ({@link
 * HloExports#ARCHITECTURES}) through an exported StableHLO program instead of the Java forward
 * pass, so {@code Models.load}, the chat engine and the server run them on XLA or IREE unchanged.
 *
 * <p>Off unless {@code jinfer.hlo.backend} (or {@code JINFER_HLO_BACKEND}) is set: it then claims
 * those architectures at a priority above the bundled ports. Loading:
 *
 * <ol>
 *   <li>the architecture's own port loads the model as usual (tokenizer, chat template, stop
 *       tokens, sampling defaults: all reused);
 *   <li>its Java model is exported ({@link HloExports#export}), or its package read from the
 *       package cache ({@link HloPackages}), compiled for the backend and given the GGUF's weights;
 *   <li>the returned {@link LoadedModel} holds an {@link HloLanguageModel} in place of the Java
 *       model. The runner is closed with the load's arena.
 * </ol>
 *
 * <p>Settings (system property, else environment variable):
 *
 * <ul>
 *   <li>{@code jinfer.hlo.backend} / {@code JINFER_HLO_BACKEND}: {@code xla} (PJRT plugin from
 *       {@code jota.xla.plugin}), {@code iree} ({@code jota.iree.*}) or {@code interpreter} (tests,
 *       tiny models only);
 *   <li>{@code jinfer.hlo.context} / {@code JINFER_HLO_CONTEXT}: positions of the program, default
 *       4096 (a state asked for more is refused);
 *   <li>{@code jinfer.hlo.prefill} / {@code JINFER_HLO_PREFILL}: prefill bucket sizes,
 *       comma-separated, default {@code 32};
 *   <li>{@code jinfer.hlo.weights} / {@code JINFER_HLO_WEIGHTS}: {@code f32} (default), {@code
 *       bf16} or {@code raw} ({@link HloExports.WeightMode});
 *   <li>{@code jinfer.hlo.draft} / {@code JINFER_HLO_DRAFT}: draft depth {@code D} (1..8) of the
 *       speculative entries ({@code draft_D}, {@code score_<D+1>}) for a checkpoint with a draft
 *       head (Qwen3.5's MTP layer), so {@link HloLanguageModel#speculate} runs; default 0: none
 *       (the draft head is not exported);
 *   <li>{@code jinfer.hlo.media} / {@code JINFER_HLO_MEDIA}: row counts of the media entries
 *       ({@code embed_N}), comma-separated, for a model whose program reads media rows (Qwen3.5:
 *       encoder output with M-RoPE positions; Gemma 4 and LFM2: an image block is one bidirectional
 *       group, read in one call, so the largest N bounds an image's rows); default none (embedding
 *       batches are refused);
 *   <li>{@code jinfer.hlo.vision} / {@code JINFER_HLO_VISION}: patch counts (multiples of 4) of the
 *       vision program's entries ({@link HloVision}: Qwen3.5, and Gemma 4's {@code gemma4v} tower,
 *       multiples of 9 for its 3×3 pooling; with {@code jinfer.hlo.media}): the image tower runs on
 *       the backend too, the smallest entry holding an image's patches (4 per decoder row); default
 *       none (the port's tower, on the CPU). {@code jinfer.hlo.vision.weights}: {@code f32}
 *       (default), {@code f16} or {@code bf16};
 *   <li>{@code jinfer.hlo.cache} / {@code JINFER_HLO_CACHE}: directory of compiled XLA executables,
 *       default {@code ~/.cache/jinfer/stablehlo-xla}; {@code none} disables it;
 *   <li>{@code jinfer.hlo.packages} / {@code JINFER_HLO_PACKAGES}: directory of exported programs
 *       ({@link HloPackages}: one {@link com.qxotic.jinfer.stablehlo.program.ProgramPackage} per
 *       model, settings and exporter code; IREE keeps its compiled {@code .vmfb} there too),
 *       default {@code ~/.cache/jinfer/stablehlo-packages}; {@code none} exports at every load.
 * </ul>
 */
public final class HloModelProvider implements ModelProvider {

    private static final System.Logger LOG = System.getLogger(HloModelProvider.class.getName());

    /** Above the bundled ports' 0: when enabled, this provider replaces them. */
    public static final int PRIORITY = 100;

    static String setting(String property, String env) {
        String v = System.getProperty(property);
        if (v == null || v.isBlank()) {
            v = System.getenv(env);
        }
        return v == null || v.isBlank() ? null : v.trim();
    }

    /** The configured backend, or null when the provider is off. */
    static String backend() {
        return setting("jinfer.hlo.backend", "JINFER_HLO_BACKEND");
    }

    /** What this provider claims when enabled: the exported architectures that chat. */
    public static final Set<String> SERVED =
            HloExports.ARCHITECTURES.stream()
                    .filter(a -> !a.equals("qwen3")) // retrieval-only port, no chat path
                    .collect(java.util.stream.Collectors.toUnmodifiableSet());

    @Override
    public Set<String> architectures() {
        return backend() == null ? Set.of() : SERVED;
    }

    // Claiming an architecture claims every kind: the non-language kinds go to its own port.

    /**
     * {@code media} ({@code mmproj}) when media entries are exported ({@code jinfer.hlo.media}),
     * else none, so attaching a projector is refused at load instead of failing on the first image.
     * A model whose program does not read media rows (every architecture but Qwen3.5, Qwen4, Gemma
     * 4, LFM2 and LFM3) is refused at load with a projector attached.
     */
    @Override
    public Map<String, String> companionFiles() {
        if (backend() == null) {
            return Map.of();
        }
        HloExports.Settings s = settings();
        Map<String, String> m = new java.util.HashMap<>();
        if (s.mediaRows().length > 0) {
            m.put("media", "mmproj");
        }
        if (s.draftDepth() > 0) { // Qwen4's draft block ships as mtp-*.gguf
            m.put("speculation", "mtp");
        }
        return Map.copyOf(m);
    }

    @Override
    public java.util.Optional<Retrieval> retrieval(GGUF gguf) {
        return port(gguf.getString("general.architecture")).retrieval(gguf);
    }

    @Override
    public com.qxotic.jinfer.chat.LoadedEmbedder<?> loadEmbedder(
            GGUF gguf, Path path, Arena arena, Tokenizer tokenizer) throws IOException {
        return port(gguf.getString("general.architecture"))
                .loadEmbedder(gguf, path, arena, tokenizer);
    }

    @Override
    public com.qxotic.jinfer.chat.LoadedReranker<?> loadReranker(
            GGUF gguf, Path path, Arena arena, Tokenizer tokenizer) throws IOException {
        return port(gguf.getString("general.architecture"))
                .loadReranker(gguf, path, arena, tokenizer);
    }

    @Override
    public com.qxotic.jinfer.chat.DecisionModel loadDecisionModel(
            GGUF gguf, Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        return port(gguf.getString("general.architecture"))
                .loadDecisionModel(gguf, path, arena, companions, tokenizer);
    }

    @Override
    public int priority() {
        return PRIORITY;
    }

    /**
     * Patch counts of the vision program's entries ({@code jinfer.hlo.vision}), empty: the port's
     * tower on the CPU.
     */
    static int[] visionPatches() {
        String v = setting("jinfer.hlo.vision", "JINFER_HLO_VISION");
        return v == null
                ? new int[0]
                : Arrays.stream(v.split(","))
                        .map(String::trim)
                        .filter(t -> !t.isEmpty())
                        .mapToInt(Integer::parseInt)
                        .distinct()
                        .toArray();
    }

    /** The export settings from the system properties / environment. */
    public static HloExports.Settings settings() {
        String ctx = setting("jinfer.hlo.context", "JINFER_HLO_CONTEXT");
        String prefill = setting("jinfer.hlo.prefill", "JINFER_HLO_PREFILL");
        String weights = setting("jinfer.hlo.weights", "JINFER_HLO_WEIGHTS");
        String draft = setting("jinfer.hlo.draft", "JINFER_HLO_DRAFT");
        String media = setting("jinfer.hlo.media", "JINFER_HLO_MEDIA");
        int[] buckets =
                Arrays.stream((prefill == null ? "32" : prefill).split(","))
                        .map(String::trim)
                        .filter(t -> !t.isEmpty())
                        .mapToInt(Integer::parseInt)
                        .filter(t -> t > 1)
                        .distinct()
                        .toArray();
        int[] rows = new int[buckets.length + 1];
        rows[0] = 1;
        System.arraycopy(buckets, 0, rows, 1, buckets.length);
        return new HloExports.Settings(
                ctx == null ? 4096 : Integer.parseInt(ctx),
                rows,
                weights == null ? HloExports.WeightMode.F32 : HloExports.WeightMode.parse(weights),
                draft == null ? 0 : Integer.parseInt(draft),
                media == null
                        ? new int[0]
                        : Arrays.stream(media.split(","))
                                .map(String::trim)
                                .filter(t -> !t.isEmpty())
                                .mapToInt(Integer::parseInt)
                                .distinct()
                                .toArray());
    }

    @Override
    public LoadedModel<?> loadLanguage(
            GGUF gguf, Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        String backend = backend();
        if (backend == null) {
            throw new IllegalStateException("jinfer.hlo.backend is not set");
        }
        String arch = gguf.getString("general.architecture");
        ModelProvider port = port(arch);
        LoadedModel<?> base = port.loadLanguage(gguf, path, arena, companions, tokenizer);
        Map<String, MemoryView<MemorySegment>> tensors = ModelLoader.loadTensors(path, gguf, arena);
        Path mtp = companions.get("speculation");
        if (mtp != null) {
            tensors = HloExports.withSidecar(arch, tensors, HloPackages.sidecarTensors(mtp, arena));
        }
        HloExports.Settings settings = settings();
        long t0 = System.nanoTime();
        HloPackages.Packaged packaged =
                HloPackages.exportOrRead(base.model(), gguf, tensors, settings, packagesDir());
        ExportedModel exported = packaged.pkg().model();
        if (companions.containsKey("media")
                && exported.manifest().entries(EntryPoint.Kind.EMBED).isEmpty()) {
            throw new UnsupportedOperationException(
                    "'"
                            + arch
                            + "' does not read media rows on StableHLO (only qwen35, qwen4exp,"
                            + " gemma4, lfm2 and lfm3 with jinfer.hlo.media): load it without its"
                            + " media companion");
        }
        long t1 = System.nanoTime();
        HloRunner runner = open(backend, exported, packaged.dir(), packaged.pkg().fusedDecode());
        long t2, t3;
        try {
            t2 = System.nanoTime();
            runner.bindWeights(GgufWeights.of(tensors, packaged.pkg().weightFallbacks()));
            t3 = System.nanoTime();
            LOG.log(
                    System.Logger.Level.INFO,
                    "{0} on StableHLO/{1} ({2} weights, context {3}, entries {4}): {5} {6} s,"
                            + " runner {7} s ({9}), weights {8} s",
                    path.getFileName(),
                    backend,
                    settings.weights(),
                    settings.contextCapacity(),
                    Arrays.toString(settings.rowCounts()),
                    packaged.cached() ? "package read" : "export",
                    String.format("%.1f", (t1 - t0) / 1e9),
                    String.format("%.1f", (t2 - t1) / 1e9),
                    String.format("%.1f", (t3 - t2) / 1e9),
                    runner.compileSummary());
            closeWith(arena, runner);
        } catch (RuntimeException | Error failure) {
            runner.close();
            throw failure;
        }
        Multimodal media = base.model() instanceof Multimodal m ? m : null;
        int[] vision = visionPatches();
        if (vision.length > 0 && media != null && companions.containsKey("media")) {
            if (!arch.equals("qwen35") && !arch.equals("gemma4") && !arch.equals("qwen4exp")) {
                throw new UnsupportedOperationException(
                        "jinfer.hlo.vision: only qwen35's, qwen4exp's and gemma4's vision towers"
                                + " are exported,"
                                + " not '"
                                + arch
                                + "'s");
            }
            String vw = setting("jinfer.hlo.vision.weights", "JINFER_HLO_VISION_WEIGHTS");
            long v0 = System.nanoTime();
            media =
                    HloVision.wrap(
                            media,
                            companions.get("media"),
                            backend,
                            vision,
                            HloVision.weightType(vw == null ? "f32" : vw),
                            arena);
            LOG.log(
                    System.Logger.Level.INFO,
                    "vision tower on StableHLO/{0} (entries {1}): {2} s",
                    backend,
                    Arrays.toString(vision),
                    String.format("%.1f", (System.nanoTime() - v0) / 1e9));
        }
        HloLanguageModel<ContextConfiguration> model =
                new HloLanguageModel<>(
                        base.model().configuration(),
                        exported,
                        runner,
                        packaged.pkg().checkpoints().orElse(null),
                        media);
        Map<String, Object> description = new java.util.LinkedHashMap<>();
        description.put("route", "hlo");
        description.put("backend", backend);
        description.put(
                "weights", settings.weights().toString().toLowerCase(java.util.Locale.ROOT));
        description.put("context", settings.contextCapacity());
        description.put("prefill", Arrays.toString(settings.rowCounts()));
        description.put("draft", settings.draftDepth());
        description.put("media", Arrays.toString(settings.mediaRows()));
        description.put("vision", Arrays.toString(vision));
        description.put("package", packaged.cached() ? "read" : "exported");
        description.put("export_ms", (t1 - t0) / 1e6);
        description.put("compile_ms", (t2 - t1) / 1e6);
        description.put("bind_ms", (t3 - t2) / 1e6);
        Map<String, Object> runtime = runner.describe();
        if (!runtime.isEmpty()) description.put("runtime", runtime);
        model.backendDescription(description);
        model.keepAlive(arena); // the runner closes with it: see keepAlive
        return new LoadedModel<>(
                model,
                base.tokenizer(),
                base.chatTemplateSource(),
                base.stopTokens(),
                base.seed(),
                base.template(),
                base.samplingDefaults());
    }

    /** The highest-priority other provider claiming {@code arch}: the architecture's own port. */
    static ModelProvider port(String arch) {
        return ServiceLoader.load(ModelProvider.class).stream()
                .map(ServiceLoader.Provider::get)
                .filter(p -> !(p instanceof HloModelProvider))
                .filter(p -> p.architectures().contains(arch))
                .max(
                        Comparator.comparingInt(ModelProvider::priority)
                                .thenComparing(
                                        p -> p.getClass().getName(), Comparator.reverseOrder()))
                .orElseThrow(
                        () ->
                                new IllegalArgumentException(
                                        "no jinfer port on the classpath loads '" + arch + "'"));
    }

    /** The package cache directory, or null when disabled. */
    static Path packagesDir() {
        String dir = setting("jinfer.hlo.packages", "JINFER_HLO_PACKAGES");
        if (dir == null) {
            return Path.of(
                    System.getProperty("user.home"), ".cache", "jinfer", "stablehlo-packages");
        }
        return dir.equals("none") ? null : Path.of(dir);
    }

    /** A runner for {@code exported} on {@code backend}. */
    public static HloRunner open(String backend, ExportedModel exported) {
        return open(backend, exported, null);
    }

    /**
     * A runner for {@code exported} on {@code backend}; with {@code packageDir} (the program's
     * package, may be null) IREE reads and writes its compiled module there.
     */
    public static HloRunner open(String backend, ExportedModel exported, Path packageDir) {
        return open(backend, exported, packageDir, false);
    }

    /**
     * As {@link #open(String, ExportedModel, Path)}; {@code fusedDecode} (the package is shaped for
     * a fused decode, {@link com.qxotic.jinfer.stablehlo.program.ProgramPackage#fusedDecode()})
     * selects the backend's fusion: IREE compiles with the mmt4d ukernels off, see {@link
     * #fusedDecode(IreeConfig)}.
     */
    public static HloRunner open(
            String backend, ExportedModel exported, Path packageDir, boolean fusedDecode) {
        return switch (backend) {
            case "xla" -> {
                XlaConfig config = XlaConfig.fromEnvironment();
                if (XlaPlugin.configured(config).isEmpty()) {
                    throw new IllegalStateException(
                            "jinfer.hlo.backend=xla but no PJRT plugin is configured"
                                    + " (jota.xla.plugin / JOTA_XLA_PLUGIN)");
                }
                String cache = setting("jinfer.hlo.cache", "JINFER_HLO_CACHE");
                Path dir =
                        cache == null
                                ? Path.of(
                                        System.getProperty("user.home"),
                                        ".cache",
                                        "jinfer",
                                        "stablehlo-xla")
                                : cache.equals("none") ? null : Path.of(cache);
                var clientOptions =
                        config.lookup(XlaConfig.CLIENT_OPTIONS)
                                .map(v -> XlaClientOptions.parse(v.value()))
                                .orElse(Map.of());
                yield new XlaHloRunner(exported, XlaPlugin.load(config), dir, clientOptions);
            }
            case "iree" ->
                    new IreeHloRunner(
                            exported,
                            fusedDecode ? fusedDecode(IreeConfig.load()) : IreeConfig.load(),
                            packageDir == null ? null : packageDir.resolve("iree"));
            case "interpreter" -> new InterpreterHloRunner(exported);
            default ->
                    throw new IllegalArgumentException(
                            "jinfer.hlo.backend=" + backend + ": xla, iree or interpreter");
        };
    }

    /**
     * {@code config} for a program shaped for a fused decode: the mmt4d ukernels off on llvm-cpu
     * ({@code --iree-llvmcpu-enable-ukernels=none}: the decode is not fused into the contraction
     * with them on), ahead of the user's own flags, which still override it. Other targets are
     * unchanged.
     */
    static IreeConfig fusedDecode(IreeConfig config) {
        if (!config.targetDevice().equals("local")
                || !config.targetBackends().contains("llvm-cpu")) {
            return config;
        }
        return config.withFirstFlags(List.of("--iree-llvmcpu-enable-ukernels=none"));
    }

    /** Closes {@code runner} when {@code arena} closes (the weights' lifetime). */
    private static void closeWith(Arena arena, HloRunner runner) {
        MemorySegment.NULL.reinterpret(arena, s -> runner.close());
    }
}
