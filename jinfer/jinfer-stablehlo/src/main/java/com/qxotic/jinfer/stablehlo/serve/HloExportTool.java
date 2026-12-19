package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.chat.JsonCodec;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.models.qwen3.Qwen3;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.ir.Block;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Region;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Exports a GGUF language model (and optionally its mmproj's vision tower) as StableHLO files, no
 * backend involved:
 *
 * <pre>
 * HloExportTool MODEL.gguf --out DIR [--name NAME] [--context 4096] [--prefill 32,128]
 *               [--weights f32|bf16|raw|raw_fused] [--draft D [--mtp MTP.gguf]] [--media 64,256]
 *               [--entries] [--only ENTRY[,ENTRY...]] [--force]
 *               [--mmproj MMPROJ.gguf --vision 256,1024 [--vision-weights f32|f16|bf16]]
 * </pre>
 *
 * {@code --mtp}: the draft block of a model that ships it apart (Qwen4's {@code mtp-*.gguf}),
 * exported with {@code --draft}; its slots read that file ({@link HloPackages#open} with the same
 * file).
 *
 * <p>Writes {@code DIR/NAME/}: a {@link ProgramPackage} ({@code manifest.json}, {@code
 * program.vhlo.bc}, {@code program.mlir}: what {@link HloPackages#open}, {@code
 * tools/run_package.py} and the package cache read), {@code export.json} (how it was made; read by
 * no loader) and, with {@code --entries}, {@code entries/<function>.mlir} / {@code .vhlo.bc}: each
 * entry alone as {@code @main} ({@link ExportedModel#entryProgram}), for compilers that take one
 * function (PJRT, {@code iree-compile}). With {@code --mmproj} and {@code --vision}, {@code
 * DIR/NAME.vision/} holds the vision tower's package ({@link HloVision#export}).
 *
 * <p>{@code --weights raw_fused}: {@code raw}, the program shaped for IREE's decode fusion ({@link
 * HloExports.WeightMode#RAW_FUSED}); compile it with {@code --iree-llvmcpu-enable-ukernels=none}
 * ({@code JOTA_IREE_COMPILER_FLAGS}), or the decode is not fused.
 *
 * <p>{@code --only decode} keeps only the named entries ({@link ExportedModel#only}): each is the
 * same function as in the whole export, so a backend experiment on one entry compiles a fifth of
 * the program. Such a package's key ends with {@code +only:<entries>} and its default name with
 * {@code .only-<entries>}, so it is never taken for the whole one.
 *
 * <p>The settings mean what the {@code jinfer.hlo.*} properties mean to {@link HloModelProvider}
 * (defaults included), but come only from the command line, so an export is reproducible. The
 * package equals the one the provider's cache holds for the same settings (same key).
 *
 * <p>Exit status: 0 done, 1 I/O or export failure, 2 bad usage or an architecture without exporter.
 */
public final class HloExportTool {

    private HloExportTool() {}

    /** The export's sidecar, next to the package files. */
    public static final String EXPORT_JSON = "export.json";

    /** The directory of the per-entry programs. */
    public static final String ENTRIES = "entries";

    /** Suffix of the vision package's directory. */
    public static final String VISION_SUFFIX = ".vision";

    /** Parsed command line. */
    public record Args(
            Path model,
            Path out,
            String name,
            boolean defaultName,
            HloExports.Settings settings,
            boolean entries,
            boolean force,
            Path mmproj,
            int[] vision,
            String visionWeights,
            Path mtp,
            List<String> only) {}

    /** What was written. */
    public record Result(Path dir, ProgramPackage pkg, Path visionDir, List<String> warnings) {}

    /** Bad usage: exit status 2. */
    public static final class UsageException extends IllegalArgumentException {
        public UsageException(String message) {
            super(message);
        }
    }

    public static void main(String[] argv) {
        System.exit(run(argv, System.out, System.err));
    }

    /** {@link #main} without exiting: the exit status. */
    public static int run(String[] argv, PrintStream out, PrintStream err) {
        if (argv.length == 0 || argv[0].equals("--help") || argv[0].equals("-h")) {
            out.println(USAGE);
            return argv.length == 0 ? 2 : 0;
        }
        Args args;
        try {
            args = parse(argv);
        } catch (UsageException e) {
            err.println("HloExportTool: " + e.getMessage());
            err.println(USAGE);
            return 2;
        }
        try {
            Result r = export(args, out);
            for (String w : r.warnings()) {
                err.println("warning: " + w);
            }
            return 0;
        } catch (UsageException | UnsupportedOperationException e) {
            err.println("HloExportTool: " + e.getMessage());
            return 2;
        } catch (IOException | RuntimeException e) {
            err.println("HloExportTool: " + e);
            e.printStackTrace(err);
            return 1;
        }
    }

    static final String USAGE =
            """
            usage: HloExportTool MODEL.gguf --out DIR [--name NAME] [--context 4096]
                     [--prefill 32[,128...]] [--weights f32|bf16|raw|raw_fused] [--draft D [--mtp MTP.gguf]]
                     [--media N[,N...]] [--entries] [--only ENTRY[,ENTRY...]] [--force]
                     [--mmproj MMPROJ.gguf --vision N[,N...] [--vision-weights f32|f16|bf16]]\
            """;

    /** Parses the command line. */
    public static Args parse(String... argv) {
        Path model = null, out = null, mmproj = null, mtp = null;
        String name = null, weights = "f32", visionWeights = "f32";
        int context = 4096, draft = 0;
        int[] prefill = {32}, media = {}, vision = {};
        boolean entries = false, force = false;
        List<String> only = null;
        for (int i = 0; i < argv.length; i++) {
            String a = argv[i];
            switch (a) {
                case "--out" -> out = Path.of(value(argv, ++i, a));
                case "--name" -> name = value(argv, ++i, a);
                case "--context" -> context = integer(value(argv, ++i, a), a);
                case "--prefill" -> prefill = integers(value(argv, ++i, a), a);
                case "--weights" -> weights = value(argv, ++i, a);
                case "--draft" -> draft = integer(value(argv, ++i, a), a);
                case "--media" -> media = integers(value(argv, ++i, a), a);
                case "--mmproj" -> mmproj = Path.of(value(argv, ++i, a));
                case "--mtp" -> mtp = Path.of(value(argv, ++i, a));
                case "--vision" -> vision = integers(value(argv, ++i, a), a);
                case "--vision-weights" -> visionWeights = value(argv, ++i, a);
                case "--entries" -> entries = true;
                case "--only" -> {
                    only = List.of(value(argv, ++i, a).split(",", -1));
                    if (only.stream().anyMatch(String::isBlank)) {
                        throw new UsageException("bad --only " + String.join(",", only));
                    }
                }
                case "--force" -> force = true;
                default -> {
                    if (a.startsWith("-") || model != null) {
                        throw new UsageException("unexpected argument " + a);
                    }
                    model = Path.of(a);
                }
            }
        }
        if (model == null) {
            throw new UsageException("no MODEL.gguf");
        }
        if (out == null) {
            throw new UsageException("no --out DIR");
        }
        if (mtp != null && draft == 0) {
            throw new UsageException("--mtp needs --draft D (the draft block's depth)");
        }
        if (vision.length > 0 && mmproj == null) {
            throw new UsageException("--vision needs --mmproj");
        }
        if (mmproj != null && vision.length == 0) {
            throw new UsageException("--mmproj needs --vision (the vision entries' patch counts)");
        }
        HloExports.WeightMode mode;
        try {
            mode = HloExports.WeightMode.parse(weights);
            HloVision.weightType(visionWeights);
        } catch (IllegalArgumentException e) {
            throw new UsageException(e.getMessage());
        }
        int[] buckets = Arrays.stream(prefill).filter(t -> t > 1).distinct().sorted().toArray();
        int[] rows = new int[buckets.length + 1];
        rows[0] = 1;
        System.arraycopy(buckets, 0, rows, 1, buckets.length);
        HloExports.Settings s;
        try {
            s =
                    new HloExports.Settings(
                            context,
                            rows,
                            mode,
                            draft,
                            Arrays.stream(media).distinct().sorted().toArray());
        } catch (IllegalArgumentException e) {
            throw new UsageException(e.getMessage());
        }
        boolean byDefault = name == null;
        if (byDefault) {
            name = defaultName(model, s) + (only == null ? "" : ".only-" + String.join("-", only));
        }
        if (name.isBlank() || name.contains("/") || name.startsWith(".")) {
            throw new UsageException("bad --name " + name);
        }
        return new Args(
                model,
                out,
                name,
                byDefault,
                s,
                entries,
                force,
                mmproj,
                Arrays.stream(vision).distinct().sorted().toArray(),
                visionWeights,
                mtp,
                only);
    }

    /**
     * {@code <gguf base name>.ctx<C>.p<T>[-<T>...].<weights>[.d<D>][.m<N>[-<N>...]]}; {@code p1}
     * when there is no prefill bucket.
     */
    static String defaultName(Path model, HloExports.Settings s) {
        String base = model.getFileName().toString();
        if (base.toLowerCase(Locale.ROOT).endsWith(".gguf")) {
            base = base.substring(0, base.length() - 5);
        }
        int[] buckets = Arrays.stream(s.rowCounts()).filter(t -> t > 1).toArray();
        StringBuilder n = new StringBuilder(base);
        n.append(".ctx").append(s.contextCapacity());
        n.append(".p").append(buckets.length == 0 ? "1" : join(buckets));
        n.append('.').append(s.weights().name().toLowerCase(Locale.ROOT));
        if (s.draftDepth() > 0) {
            n.append(".d").append(s.draftDepth());
        }
        if (s.mediaRows().length > 0) {
            n.append(".m").append(join(s.mediaRows()));
        }
        return n.toString();
    }

    private static String join(int[] v) {
        return Arrays.stream(v).mapToObj(Integer::toString).collect(Collectors.joining("-"));
    }

    /** Exports as {@code args} says, logging to {@code log}. */
    public static Result export(Args args, PrintStream log) throws IOException {
        return export(args, log, null);
    }

    /**
     * {@link #export(Args, PrintStream)} with the port given {@code tokenizer} (null: the GGUF's
     * own), for a GGUF without one (tests).
     */
    static Result export(Args args, PrintStream log, Tokenizer tokenizer) throws IOException {
        if (!args.defaultName()) { // fail before loading; a default name is known after export
            prepare(args.out().resolve(args.name()), args.force());
            if (args.mmproj() != null) {
                prepare(args.out().resolve(args.name() + VISION_SUFFIX), args.force());
            }
        }
        List<String> warnings = new ArrayList<>();
        HloExports.Settings s = args.settings();
        try (Arena arena = Arena.ofShared()) {
            GGUF gguf;
            Map<String, MemoryView<MemorySegment>> tensors;
            LanguageModel<?, ?, ?> model;
            String arch;
            long t0 = System.nanoTime();
            try (FileChannel channel = FileChannel.open(args.model(), StandardOpenOption.READ)) {
                gguf = ModelLoader.readGguf(channel, args.model().getFileName().toString());
                arch = gguf.getString("general.architecture");
                if (!HloExports.ARCHITECTURES.contains(arch)) {
                    throw new UnsupportedOperationException(
                            "no StableHLO exporter for architecture '"
                                    + arch
                                    + "' (exported: "
                                    + new java.util.TreeSet<>(HloExports.ARCHITECTURES)
                                    + ")");
                }
                model = load(arch, gguf, args.model(), args.mtp(), arena, tokenizer);
                tensors = ModelLoader.loadTensors(channel, gguf, arena);
                if (args.mtp() != null) {
                    tensors =
                            HloExports.withSidecar(
                                    arch, tensors, HloPackages.sidecarTensors(args.mtp(), arena));
                }
            }
            long t1 = System.nanoTime();
            log.printf(
                    "%s: %s, %d tensors, loaded in %.1f s%n",
                    args.model().getFileName(), arch, tensors.size(), (t1 - t0) / 1e9);
            int maxContext = model.configuration().maxContextLength();
            if (maxContext > 0 && s.contextCapacity() > maxContext) {
                warnings.add(
                        "--context "
                                + s.contextCapacity()
                                + " exceeds the model's own context length "
                                + maxContext);
            }
            ProgramPackage pkg = HloPackages.export(model, gguf, tensors, s);
            ProgramManifest exported = pkg.model().manifest(); // before --only: names, warnings
            if (args.only() != null) {
                ExportedModel reduced;
                try {
                    reduced = pkg.model().only(args.only());
                } catch (IllegalArgumentException e) {
                    throw new UsageException("--only: " + e.getMessage());
                }
                pkg =
                        new ProgramPackage(
                                pkg.key() + "+only:" + String.join(",", args.only()),
                                reduced,
                                pkg.vocabularySize(),
                                pkg.maxContextLength(),
                                pkg.weightFallbacks(),
                                pkg.checkpoints(),
                                pkg.fusedDecode());
            }
            long t2 = System.nanoTime();
            ProgramManifest mf = pkg.model().manifest();
            if (s.mediaRows().length > 0 && exported.entries(EntryPoint.Kind.EMBED).isEmpty()) {
                warnings.add(arch + " reads no media rows: --media ignored (no embed entries)");
            }
            if (s.draftDepth() > 0 && exported.entries(EntryPoint.Kind.DRAFT).isEmpty()) {
                warnings.add(arch + " has no exported draft head: --draft ignored");
            }
            String name = args.name();
            if (args.defaultName()) { // named after what was exported, not what was asked
                name =
                        defaultName(
                                        args.model(),
                                        new HloExports.Settings(
                                                s.contextCapacity(),
                                                s.rowCounts(),
                                                s.weights(),
                                                exported.entries(EntryPoint.Kind.DRAFT).isEmpty()
                                                        ? 0
                                                        : s.draftDepth(),
                                                exported.entries(EntryPoint.Kind.EMBED).isEmpty()
                                                        ? new int[0]
                                                        : s.mediaRows()))
                                + (args.only() == null
                                        ? ""
                                        : ".only-" + String.join("-", args.only()));
            }
            Path dir = args.out().resolve(name);
            Path visionDir =
                    args.mmproj() == null ? null : args.out().resolve(name + VISION_SUFFIX);
            prepare(dir, args.force());
            if (visionDir != null) {
                prepare(visionDir, args.force());
            }
            if (pkg.checkpoints().isEmpty()) {
                warnings.add(
                        "no checkpoint layout in the manifest: the state cannot be moved to or"
                                + " from the Java model's checkpoints");
            }
            pkg.write(dir);
            Map<String, Object> entryInfo = entries(pkg.model(), dir, args.entries());
            long t3 = System.nanoTime();
            writeJson(
                    dir.resolve(EXPORT_JSON),
                    sidecar(
                            args, dir, arch, gguf, tensors, pkg, entryInfo, warnings, t2 - t1,
                            t3 - t2));
            log.printf(
                    "%s: %d entries %s, exported in %.1f s, written in %.1f s (program.mlir %s)%n",
                    dir,
                    mf.entryPoints().size(),
                    mf.entryPoints().stream().map(EntryPoint::function).toList(),
                    (t2 - t1) / 1e9,
                    (t3 - t2) / 1e9,
                    size(Files.size(dir.resolve(ProgramPackage.PROGRAM_TEXT))));
            if (visionDir != null) {
                HloVision.Exported v =
                        HloVision.export(
                                args.mmproj(),
                                args.vision(),
                                HloVision.weightType(args.visionWeights()),
                                arena);
                ProgramPackage vp =
                        new ProgramPackage(
                                v.key(), v.model(), 0, 0, Map.of(), java.util.Optional.empty());
                vp.write(visionDir);
                Map<String, Object> vEntries = entries(v.model(), visionDir, args.entries());
                Map<String, Object> vj = new LinkedHashMap<>();
                vj.put("tool", "HloExportTool");
                vj.put("mmproj", args.mmproj().toAbsolutePath().toString());
                vj.put("mmprojBytes", Files.size(args.mmproj()));
                vj.put("projectorType", v.projectorType());
                vj.put("patches", Arrays.stream(args.vision()).boxed().toList());
                vj.put("visionWeights", args.visionWeights());
                vj.put("entries", vEntries);
                vj.put("exportedAt", Instant.now().toString());
                writeJson(visionDir.resolve(EXPORT_JSON), vj);
                log.printf(
                        "%s: vision %s, entries %s%n",
                        visionDir,
                        v.projectorType(),
                        v.model().manifest().entryPoints().stream()
                                .map(EntryPoint::function)
                                .toList());
            }
            return new Result(dir, pkg, visionDir, warnings);
        }
    }

    /** The Java model the port loads ({@code qwen3}: its retrieval loader, no chat path). */
    private static LanguageModel<?, ?, ?> load(
            String arch, GGUF gguf, Path path, Path mtp, Arena arena, Tokenizer tokenizer)
            throws IOException {
        if (arch.equals("qwen3")) {
            return Qwen3.loadModel(path, gguf, arena, tokenizer);
        }
        return HloModelProvider.port(arch)
                .loadLanguage(
                        gguf,
                        path,
                        arena,
                        mtp == null ? Map.of() : Map.of("speculation", mtp),
                        tokenizer)
                .model();
    }

    private static void prepare(Path dir, boolean force) throws IOException {
        if (!Files.exists(dir)) {
            return;
        }
        if (!force) {
            throw new UsageException(dir + " exists (--force replaces it)");
        }
        if (!ProgramPackage.exists(dir) && !isEmpty(dir)) {
            throw new UsageException(
                    dir + " exists and is not a package: not replaced, remove it by hand");
        }
        try (Stream<Path> walk = Files.walk(dir)) {
            for (Path p : walk.sorted(Comparator.reverseOrder()).toList()) {
                Files.delete(p);
            }
        }
    }

    private static boolean isEmpty(Path dir) throws IOException {
        try (Stream<Path> s = Files.list(dir)) {
            return s.findAny().isEmpty();
        }
    }

    /**
     * Per entry: its operation count; with {@code write}, {@code entries/<fn>.mlir} and {@code
     * .vhlo.bc} (the target of the whole program, so every entry reads at the same version).
     */
    private static Map<String, Object> entries(ExportedModel m, Path dir, boolean write)
            throws IOException {
        StableHloVersion target = ProgramPackage.target(m.program());
        Path entriesDir = dir.resolve(ENTRIES);
        if (write) {
            Files.createDirectories(entriesDir);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        for (EntryPoint e : m.manifest().entryPoints()) {
            Program p = m.entryProgram(e.function());
            Map<String, Object> o = new LinkedHashMap<>();
            o.put("kind", e.kind().key());
            o.put("rows", e.rows());
            o.put("padded", e.padded());
            o.put("operations", count(p.operation()) - 1); // without the module
            if (write) {
                Path text = entriesDir.resolve(e.function() + ".mlir");
                Files.writeString(text, MlirPrinter.print(p));
                Path bc = entriesDir.resolve(e.function() + ".vhlo.bc");
                PortableArtifact.serialize(p, target, bc);
                o.put("mlirBytes", Files.size(text));
                o.put("vhloBytes", Files.size(bc));
            }
            out.put(e.function(), o);
        }
        return out;
    }

    /** Operations in {@code op}, itself included. */
    static long count(Operation op) {
        long n = 1;
        for (Region r : op.regions()) {
            for (Block b : r.blocks()) {
                for (Operation inner : b.operations()) {
                    n += count(inner);
                }
            }
        }
        return n;
    }

    private static Map<String, Object> sidecar(
            Args args,
            Path dir,
            String arch,
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            ProgramPackage pkg,
            Map<String, Object> entries,
            List<String> warnings,
            long exportNanos,
            long writeNanos)
            throws IOException {
        HloExports.Settings s = args.settings();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("tool", "HloExportTool");
        m.put("key", pkg.key());
        m.put("gguf", args.model().toAbsolutePath().toString());
        m.put("ggufBytes", Files.size(args.model()));
        m.put("ggufArchitecture", arch);
        m.put("ggufName", gguf.getStringOrDefault("general.name", ""));
        if (args.mtp() != null) {
            m.put("mtp", args.mtp().toAbsolutePath().toString());
            m.put("mtpBytes", Files.size(args.mtp()));
        }
        Map<String, Object> settings = new LinkedHashMap<>();
        settings.put("contextCapacity", s.contextCapacity());
        settings.put("rowCounts", Arrays.stream(s.rowCounts()).boxed().toList());
        settings.put("weights", s.weights().name().toLowerCase(Locale.ROOT));
        settings.put("draftDepth", s.draftDepth());
        settings.put("mediaRows", Arrays.stream(s.mediaRows()).boxed().toList());
        m.put("settings", settings); // as asked: see warnings for what was ignored
        m.put("warnings", warnings);
        m.put("stablehlo", ProgramPackage.target(pkg.model().program()).toString());
        m.put("exportSeconds", exportNanos / 1e9);
        m.put("writeSeconds", writeNanos / 1e9);
        m.put("programMlirBytes", Files.size(dir.resolve(ProgramPackage.PROGRAM_TEXT)));
        m.put("programVhloBytes", Files.size(dir.resolve(ProgramPackage.PROGRAM)));
        m.put("entries", entries);
        // tensors the program does not take: a small one may be baked into the program as
        // constants (RoPE frequency factors, a Prism rotation), so the package is tied to them
        Set<String> slots = new HashSet<>();
        for (Slot w : pkg.model().manifest().weights()) {
            slots.add(w.name());
        }
        slots.addAll(pkg.weightFallbacks().values());
        Map<String, Object> notArgs = new TreeMap<>();
        for (Map.Entry<String, MemoryView<MemorySegment>> e : tensors.entrySet()) {
            if (!slots.contains(e.getKey())) {
                MemoryView<MemorySegment> v = e.getValue();
                notArgs.put(e.getKey(), v.shape().size() * v.dataType().byteSize());
            }
        }
        m.put("tensorsNotArguments", notArgs);
        m.put("exportedAt", Instant.now().toString());
        return m;
    }

    private static void writeJson(Path file, Map<String, Object> json) {
        try {
            Files.writeString(file, JsonCodec.stringify(json, true) + "\n");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static String size(long bytes) {
        return bytes < 1 << 20
                ? (bytes >> 10) + " KiB"
                : String.format(Locale.ROOT, "%.1f MiB", bytes / (double) (1 << 20));
    }

    private static String value(String[] argv, int i, String flag) {
        if (i >= argv.length) {
            throw new UsageException(flag + " needs a value");
        }
        return argv[i];
    }

    private static int integer(String v, String flag) {
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            throw new UsageException(flag + ": not an integer: " + v);
        }
    }

    private static int[] integers(String v, String flag) {
        return Arrays.stream(v.split(","))
                .map(String::trim)
                .filter(t -> !t.isEmpty())
                .mapToInt(t -> integer(t, flag))
                .toArray();
    }
}
