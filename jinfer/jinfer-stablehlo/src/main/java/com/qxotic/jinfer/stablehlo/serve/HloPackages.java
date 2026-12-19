package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Raw;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.ir.Program;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.net.URISyntaxException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.WritableByteChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Stream;

/**
 * {@link ProgramPackage}s of loaded models: the cache key of an export, export-or-read in a cache
 * directory, and a {@link LanguageModel} from a package and a GGUF without the model's Java code.
 *
 * <p>The key is the SHA-256 of everything the program depends on:
 *
 * <ul>
 *   <li>the code that produces it: the classes of this module, of the model's port, of {@code
 *       jinfer-kernels} (RoPE schedules) and of {@code jota-stablehlo} (their jar or class
 *       directory, hashed once per JVM);
 *   <li>the GGUF's metadata and tensor table, and the data of its tensors of at most {@link
 *       #SMALL_TENSOR} bytes (an exporter may read small tensors into constants, e.g. RoPE
 *       frequency factors; matrices are always program arguments);
 *   <li>the {@link HloExports.Settings}.
 * </ul>
 */
public final class HloPackages {

    private HloPackages() {}

    private static final System.Logger LOG = System.getLogger(HloPackages.class.getName());

    /** Tensors up to this size are part of the key. */
    public static final long SMALL_TENSOR = 1 << 20;

    private static final Map<Path, String> CODE = new ConcurrentHashMap<>();

    /** The configuration a packaged model needs: what the manifest records. */
    public record PackagedConfiguration(int vocabularySize, int maxContextLength)
            implements ContextConfiguration {}

    /** The cache key of exporting {@code model} (loaded from {@code gguf}) with {@code s}. */
    public static String key(
            LanguageModel<?, ?, ?> model,
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            HloExports.Settings s) {
        MessageDigest md = sha256();
        update(md, "jinfer-stablehlo package " + ProgramPackage.FORMAT);
        for (Class<?> c :
                List.of(HloPackages.class, model.getClass(), ModelLoader.class, Program.class)) {
            update(md, codeHash(c));
        }
        update(
                md,
                "ctx=" + s.contextCapacity() + " rows=" + java.util.Arrays.toString(s.rowCounts()));
        update(md, "weights=" + s.weights());
        update(md, "draft=" + s.draftDepth());
        update(md, "media=" + java.util.Arrays.toString(s.mediaRows()));
        updateGguf(md, gguf, tensors);
        return HexFormat.of().formatHex(md.digest());
    }

    /**
     * The key of a vision package ({@link HloVision#export}): as {@link #key}, over the mmproj
     * {@code gguf} and its {@code tensors}, the entries' patch counts and the weight type.
     */
    public static String visionKey(
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            int[] patchCounts,
            com.qxotic.jota.stablehlo.type.ElementType weightType) {
        MessageDigest md = sha256();
        update(md, "jinfer-stablehlo vision package " + ProgramPackage.FORMAT);
        for (Class<?> c : List.of(HloPackages.class, ModelLoader.class, Program.class)) {
            update(md, codeHash(c));
        }
        update(md, "patches=" + java.util.Arrays.toString(patchCounts));
        update(md, "weights=" + weightType.mlir());
        updateGguf(md, gguf, tensors);
        return HexFormat.of().formatHex(md.digest());
    }

    /** {@code gguf}'s metadata and tensor table, and the data of its small tensors. */
    private static void updateGguf(
            MessageDigest md, GGUF gguf, Map<String, MemoryView<MemorySegment>> tensors) {
        try {
            GGUF.write(gguf, new DigestChannel(md));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        for (Map.Entry<String, MemoryView<MemorySegment>> e : new TreeMap<>(tensors).entrySet()) {
            MemoryView<MemorySegment> v = e.getValue();
            long bytes = v.shape().size() * v.dataType().byteSize();
            if (bytes <= SMALL_TENSOR) {
                update(md, e.getKey());
                Raw r = Raw.of(v, v.dataType(), e.getKey());
                md.update(r.vseg().asSlice(r.vbase(), bytes).asByteBuffer());
            }
        }
    }

    /**
     * The package of {@code model} in {@code cacheDir} ({@code <cacheDir>/<key>}): read if there,
     * else exported and written there. {@code cacheDir} null: exported, not written.
     */
    public static Packaged exportOrRead(
            LanguageModel<?, ?, ?> model,
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            HloExports.Settings s,
            Path cacheDir)
            throws IOException {
        String key = key(model, gguf, tensors, s);
        Path dir = cacheDir == null ? null : cacheDir.resolve(key);
        if (dir != null && ProgramPackage.exists(dir)) {
            try {
                ProgramPackage p = ProgramPackage.read(dir);
                if (p.key().equals(key)) {
                    return new Packaged(p, dir, true);
                }
            } catch (IOException | RuntimeException unreadable) { // e.g. another format: export
                LOG.log(
                        System.Logger.Level.WARNING,
                        "unreadable StableHLO package {0}, exporting: {1}",
                        dir,
                        unreadable.toString());
            }
            ExportedModel exported = HloExports.export(model, gguf, tensors, s);
            return new Packaged(packageOf(key, model, exported, s), null, false); // not rewritten
        }
        ProgramPackage p = packageOf(key, model, HloExports.export(model, gguf, tensors, s), s);
        if (dir != null) {
            p.write(dir);
        }
        return new Packaged(p, dir, false);
    }

    /**
     * The package of {@code model} exported with {@code s}, not written: the one {@link
     * #exportOrRead} would write into its cache, key included ({@code HloExportTool} writes it
     * under a name of its choosing).
     */
    public static ProgramPackage export(
            LanguageModel<?, ?, ?> model,
            GGUF gguf,
            Map<String, MemoryView<MemorySegment>> tensors,
            HloExports.Settings s) {
        return packageOf(
                key(model, gguf, tensors, s), model, HloExports.export(model, gguf, tensors, s), s);
    }

    private static ProgramPackage packageOf(
            String key,
            LanguageModel<?, ?, ?> model,
            ExportedModel exported,
            HloExports.Settings s) {
        return new ProgramPackage(
                key,
                exported,
                model.configuration().vocabularySize(),
                model.configuration().maxContextLength(),
                HloExports.weightFallbacks(exported),
                HloExports.checkpoints(model, exported),
                s.weights() == HloExports.WeightMode.RAW_FUSED);
    }

    /**
     * A package, its directory (null when not in the cache) and whether it was read from there. An
     * unreadable package in the cache (another format) is left alone: the model is exported and not
     * written.
     */
    public record Packaged(ProgramPackage pkg, Path dir, boolean cached) {}

    /**
     * A language model running the package {@code pkg} on {@code runner} ({@link
     * HloModelProvider#open}), with the weights read from {@code tensors} (the GGUF's) bound to it.
     * No model code is involved: tokenization and chat formatting are the caller's.
     */
    public static HloLanguageModel<PackagedConfiguration> model(
            ProgramPackage pkg, Map<String, MemoryView<MemorySegment>> tensors, HloRunner runner) {
        bind(runner, pkg, tensors, false);
        return packaged(pkg, runner);
    }

    /** The language model of {@code pkg} on {@code runner}, whose weights are bound. */
    private static HloLanguageModel<PackagedConfiguration> packaged(
            ProgramPackage pkg, HloRunner runner) {
        return new HloLanguageModel<>(
                new PackagedConfiguration(pkg.vocabularySize(), pkg.maxContextLength()),
                pkg.model(),
                runner,
                pkg.checkpoints().orElse(null));
    }

    /**
     * Binds the weights of {@code pkg} from {@code tensors} to {@code runner}; with {@code unload},
     * the pages of each weight's GGUF tensor are dropped ({@link MemorySegment#unload}) as soon as
     * the runner holds its copy, so the mapped file and the backend's copies are not both resident
     * until the bind ends. Only for a mapping of our own: other readers would fault the pages in
     * again.
     */
    private static void bind(
            HloRunner runner,
            ProgramPackage pkg,
            Map<String, MemoryView<MemorySegment>> tensors,
            boolean unload) {
        HloRunner.WeightSource source = GgufWeights.of(tensors, pkg.weightFallbacks());
        if (!unload) {
            runner.bindWeights(source);
            return;
        }
        runner.bindWeights(
                new HloRunner.WeightSource() {
                    @Override
                    public MemorySegment load(ProgramManifest.Slot slot, Arena arena) {
                        return source.load(slot, arena);
                    }

                    @Override
                    public void bound(ProgramManifest.Slot slot, MemorySegment data) {
                        MemoryView<MemorySegment> v = tensors.get(slot.name());
                        if (v == null) {
                            v = tensors.get(pkg.weightFallbacks().get(slot.name()));
                        }
                        // the mapping itself: what GgufWeights hands over is re-addressed
                        MemorySegment mapped = v.memory().base();
                        long bytes = v.shape().size() * v.dataType().byteSize();
                        if (mapped.isMapped()) {
                            mapped.asSlice(v.byteOffset(), bytes).unload();
                        }
                    }
                });
    }

    /**
     * Opens the package in {@code dir} on {@code backend} ({@code xla}, {@code iree}, {@code
     * interpreter}) with the weights of the GGUF file {@code gguf}; the runner is closed with
     * {@code arena}. The GGUF is mapped only while the weights are bound: every runner copies them
     * ({@link HloRunner#bindWeights}), so the mapping is closed before this returns and its pages
     * leave the process's RSS (36.5 GB of {@code RssFile} on a 35B Q4_K_M otherwise). During the
     * bind, each mapped weight's pages are dropped once copied, so the peak is not the file plus
     * the copies either.
     */
    public static HloLanguageModel<PackagedConfiguration> open(
            Path dir, Path gguf, String backend, Arena arena) throws IOException {
        return open(dir, gguf, null, backend, arena);
    }

    /**
     * {@link #open(Path, Path, String, Arena)} with the draft sidecar {@code mtp} ({@code
     * mtp-*.gguf}) whose tensors the package's draft block reads (null: none; a package that reads
     * one is refused without it).
     */
    public static HloLanguageModel<PackagedConfiguration> open(
            Path dir, Path gguf, Path mtp, String backend, Arena arena) throws IOException {
        ProgramPackage pkg = ProgramPackage.read(dir);
        boolean readsSidecar =
                pkg.model().manifest().weights().stream()
                        .anyMatch(w -> w.name().startsWith("mtp:"));
        if (readsSidecar && mtp == null) {
            throw new IllegalArgumentException(
                    dir
                            + ": the package's draft block reads the model's mtp-*.gguf sidecar:"
                            + " pass it");
        }
        HloRunner runner = HloModelProvider.open(backend, pkg.model(), dir, pkg.fusedDecode());
        try {
            HloLanguageModel<PackagedConfiguration> m;
            // the mapping lives only for the bind: unmapped when this arena closes
            try (Arena mapping = Arena.ofShared()) {
                Map<String, MemoryView<MemorySegment>> tensors;
                String arch;
                try (FileChannel channel = FileChannel.open(gguf, StandardOpenOption.READ)) {
                    GGUF g = ModelLoader.readGguf(channel, gguf.getFileName().toString());
                    arch = g.getString("general.architecture");
                    tensors = ModelLoader.loadTensors(channel, g, mapping);
                }
                if (readsSidecar) {
                    tensors = HloExports.withSidecar(arch, tensors, sidecarTensors(mtp, mapping));
                }
                bind(runner, pkg, tensors, true);
                m = packaged(pkg, runner);
            }
            MemorySegment.NULL.reinterpret(arena, ignored -> runner.close());
            m.keepAlive(arena); // the runner closes with it: see keepAlive
            return m;
        } catch (IOException | RuntimeException | Error e) {
            runner.close();
            throw e;
        }
    }

    /** The tensors of the GGUF file {@code path}, mapped for {@code arena}'s lifetime. */
    static Map<String, MemoryView<MemorySegment>> sidecarTensors(Path path, Arena arena)
            throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF g = ModelLoader.readGguf(channel, path.getFileName().toString());
            return ModelLoader.loadTensors(channel, g, arena);
        }
    }

    /** SHA-256 of the jar or class directory {@code c} was loaded from. */
    static String codeHash(Class<?> c) {
        Path location;
        try {
            location = Path.of(c.getProtectionDomain().getCodeSource().getLocation().toURI());
        } catch (URISyntaxException | NullPointerException e) {
            return "class " + c.getName(); // no code source (e.g. a JDK class): name only
        }
        return CODE.computeIfAbsent(location, HloPackages::hashTree);
    }

    private static String hashTree(Path location) {
        MessageDigest md = sha256();
        try {
            if (Files.isDirectory(location)) {
                try (Stream<Path> walk = Files.walk(location)) {
                    for (Path p : walk.filter(Files::isRegularFile).sorted().toList()) {
                        update(md, location.relativize(p).toString());
                        md.update(Files.readAllBytes(p));
                    }
                }
            } else {
                md.update(Files.readAllBytes(location));
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return HexFormat.of().formatHex(md.digest());
    }

    private static void update(MessageDigest md, String s) {
        byte[] b = s.getBytes(StandardCharsets.UTF_8);
        md.update(ByteBuffer.allocate(4).putInt(b.length).flip());
        md.update(b);
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** A channel feeding a digest. */
    private record DigestChannel(MessageDigest md) implements WritableByteChannel {
        @Override
        public int write(ByteBuffer src) {
            int n = src.remaining();
            md.update(src);
            return n;
        }

        @Override
        public boolean isOpen() {
            return true;
        }

        @Override
        public void close() {}
    }
}
