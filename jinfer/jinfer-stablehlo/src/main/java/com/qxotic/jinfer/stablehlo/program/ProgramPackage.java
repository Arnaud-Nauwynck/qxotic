package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.chat.JsonCodec;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints.Part;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.stablehlo.ir.Block;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Region;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirParser;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.FloatFormat;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.stablehlo.type.Type;
import com.qxotic.jota.stablehlo.vhlo.VhloException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Stream;

/**
 * An exported model saved as a directory, so it runs again without exporting, and without the
 * model's Java code: anything that reads StableHLO and this manifest can run it on the GGUF's
 * tensors.
 *
 * <pre>
 * &lt;dir&gt;/manifest.json     what {@link ProgramManifest} holds, plus the rest below
 * &lt;dir&gt;/program.vhlo.bc   the program, a VHLO portable artifact for the oldest StableHLO
 *                         version that holds it ({@link #target}), so older readers (jaxlib) read it
 * &lt;dir&gt;/program.mlir      the same program as text, for reading
 * </pre>
 *
 * <p>{@code manifest.json}: {@code format} ({@link #FORMAT}), {@code key} (what produced it, see
 * {@code serve.HloPackages}), {@code architecture}, {@code contextCapacity}, {@code
 * vocabularySize}, {@code maxContextLength} (the model's own), {@code weights} and {@code state}
 * ({@code name}, {@code type} as MLIR text), {@code entryPoints} ({@code function}, {@code rows},
 * {@code padded}, {@code kind} when not {@code forward}), {@code weightFallbacks} (slot → GGUF
 * tensor read when the slot's own tensor is absent, e.g. a tied {@code output.weight}) and, when
 * the state has a checkpoint layout, {@code checkpoints}: the {@link KvCheckpoints} parts in blob
 * order, each one {@code {"rows": slot}}, {@code {"whole": slot}}, {@code {"zeroRows": bytes}} or
 * {@code {"zeros": bytes, "checked": b, "what": text}}.
 *
 * <p>{@code fusedDecode}: the program is shaped for a backend that fuses a weight decode into its
 * contraction ({@code HloExports.WeightMode#RAW_FUSED}), written as {@code "fusedDecode": true}
 * when set; absent (packages before it) is false. Such a program needs the backend's fusion on
 * (IREE: the mmt4d ukernels off).
 *
 * <p>Weights are not in the package: slot names are GGUF tensor names.
 */
public record ProgramPackage(
        String key,
        ExportedModel model,
        int vocabularySize,
        int maxContextLength,
        Map<String, String> weightFallbacks,
        Optional<KvCheckpoints> checkpoints,
        boolean fusedDecode) {

    /** A package not shaped for a fused decode. */
    public ProgramPackage(
            String key,
            ExportedModel model,
            int vocabularySize,
            int maxContextLength,
            Map<String, String> weightFallbacks,
            Optional<KvCheckpoints> checkpoints) {
        this(key, model, vocabularySize, maxContextLength, weightFallbacks, checkpoints, false);
    }

    /** Version of the directory layout and manifest. */
    public static final int FORMAT = 1;

    /** Oldest StableHLO version a package is written for (major 1: stable VHLO). */
    public static final StableHloVersion OLDEST_TARGET = new StableHloVersion(1, 0, 0);

    /**
     * Element types every StableHLO 1.x reads; a program with another (newer minifloats) is written
     * for {@link StableHloVersion#CURRENT}, since VHLO conversion does not gate types.
     */
    private static final Set<FloatFormat> OLD_FLOATS =
            EnumSet.of(
                    FloatFormat.BF16,
                    FloatFormat.F16,
                    FloatFormat.F32,
                    FloatFormat.F64,
                    FloatFormat.F8E4M3FN,
                    FloatFormat.F8E5M2);

    public static final String MANIFEST = "manifest.json";
    public static final String PROGRAM = "program.vhlo.bc";
    public static final String PROGRAM_TEXT = "program.mlir";

    public ProgramPackage {
        weightFallbacks = Map.copyOf(weightFallbacks);
    }

    /**
     * Writes the package into {@code dir}, which must not exist: the files go to a sibling
     * temporary directory first, renamed to {@code dir} at the end, so a reader never sees a
     * partial package. If another writer created {@code dir} first, that one is kept.
     */
    public void write(Path dir) throws IOException {
        Path parent = dir.toAbsolutePath().getParent();
        Files.createDirectories(parent);
        Artifact artifact = artifact(model.program());
        Path tmp = Files.createTempDirectory(parent, dir.getFileName() + ".tmp");
        try {
            // a temporary directory is owner-only (0700): the package is not secret
            try {
                Files.setPosixFilePermissions(
                        tmp, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x"));
            } catch (UnsupportedOperationException notPosix) {
                // keep the default
            }
            Files.writeString(tmp.resolve(PROGRAM_TEXT), MlirPrinter.print(model.program()));
            Files.write(tmp.resolve(PROGRAM), artifact.bytes());
            Files.writeString(
                    tmp.resolve(MANIFEST),
                    JsonCodec.stringify(json(artifact.target()), true) + "\n");
            try {
                Files.move(tmp, dir, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmp, dir);
            }
        } catch (IOException raced) {
            // rename onto an existing directory: FileAlreadyExists, DirectoryNotEmpty or (Linux)
            // a plain FileSystemException "Directory not empty"; keep the complete one there
            if (!exists(dir)) {
                throw raced;
            }
        } finally {
            deleteTree(tmp);
        }
    }

    /** Reads the package in {@code dir}. */
    public static ProgramPackage read(Path dir) throws IOException {
        Object parsed = JsonCodec.parse(Files.readString(dir.resolve(MANIFEST)));
        if (!(parsed instanceof Map<?, ?> m)) {
            throw new IOException(dir.resolve(MANIFEST) + ": not a JSON object");
        }
        int format = integer(m, "format");
        if (format != FORMAT) {
            throw new IOException(dir + ": package format " + format + ", expected " + FORMAT);
        }
        Program program = PortableArtifact.deserialize(dir.resolve(PROGRAM));
        List<EntryPoint> entries = new ArrayList<>();
        for (Object e : list(m, "entryPoints")) {
            Map<?, ?> o = (Map<?, ?>) e;
            entries.add(
                    new EntryPoint(
                            string(o, "function"),
                            integer(o, "rows"),
                            Boolean.TRUE.equals(o.get("padded")),
                            EntryPoint.Kind.of((String) o.get("kind"))));
        }
        ProgramManifest manifest =
                new ProgramManifest(
                        string(m, "architecture"),
                        integer(m, "contextCapacity"),
                        slots(list(m, "weights")),
                        slots(list(m, "state")),
                        entries);
        Map<String, String> fallbacks = new LinkedHashMap<>();
        if (m.get("weightFallbacks") instanceof Map<?, ?> f) {
            f.forEach((k, v) -> fallbacks.put((String) k, (String) v));
        }
        Optional<KvCheckpoints> checkpoints = Optional.empty();
        if (m.get("checkpoints") instanceof List<?> parts) {
            List<Part> p = new ArrayList<>();
            for (Object o : parts) {
                p.add(part((Map<?, ?>) o));
            }
            checkpoints = Optional.of(KvCheckpoints.of(p));
        }
        return new ProgramPackage(
                string(m, "key"),
                new ExportedModel(program, manifest),
                integer(m, "vocabularySize"),
                integer(m, "maxContextLength"),
                fallbacks,
                checkpoints,
                Boolean.TRUE.equals(m.get("fusedDecode")));
    }

    /** Whether {@code dir} holds a complete package (its manifest is written last). */
    public static boolean exists(Path dir) {
        return Files.isRegularFile(dir.resolve(MANIFEST))
                && Files.isRegularFile(dir.resolve(PROGRAM));
    }

    /**
     * The oldest StableHLO version, from {@link #OLDEST_TARGET} to {@link
     * StableHloVersion#CURRENT}, whose VHLO holds every operation of {@code program} (a reader at
     * that version or later reads the artifact).
     */
    public static StableHloVersion target(Program program) {
        return artifact(program).target();
    }

    private record Artifact(StableHloVersion target, byte[] bytes) {}

    private static Artifact artifact(Program program) {
        StableHloVersion current = StableHloVersion.CURRENT;
        if (usesOnlyOldTypes(program.operation())) {
            for (int minor = OLDEST_TARGET.minor(); minor < current.minor(); minor++) {
                StableHloVersion v = new StableHloVersion(current.major(), minor, 0);
                try {
                    return new Artifact(v, PortableArtifact.serialize(program, v));
                } catch (VhloException notThere) {
                    // an operation or attribute value of a later version
                }
            }
        }
        return new Artifact(current, PortableArtifact.serialize(program, current));
    }

    private static boolean usesOnlyOldTypes(Operation op) {
        for (Type t : op.resultTypes()) {
            if (!oldType(t)) {
                return false;
            }
        }
        for (Region r : op.regions()) {
            for (Block b : r.blocks()) {
                for (Value a : b.arguments()) {
                    if (!oldType(a.type())) {
                        return false;
                    }
                }
                for (Operation inner : b.operations()) {
                    if (!usesOnlyOldTypes(inner)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    private static boolean oldType(Type t) {
        return !(t instanceof TensorType tt)
                || !(tt.elementType() instanceof FloatType f)
                || OLD_FLOATS.contains(f.format());
    }

    private Map<String, Object> json(StableHloVersion target) {
        ProgramManifest mf = model.manifest();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("format", FORMAT);
        m.put("key", key);
        m.put("stablehlo", target.toString());
        m.put("architecture", mf.architecture());
        m.put("contextCapacity", mf.contextCapacity());
        m.put("vocabularySize", vocabularySize);
        m.put("maxContextLength", maxContextLength);
        List<Object> entries = new ArrayList<>();
        for (EntryPoint e : mf.entryPoints()) {
            Map<String, Object> o = new LinkedHashMap<>();
            o.put("function", e.function());
            o.put("rows", e.rows());
            o.put("padded", e.padded());
            if (e.kind() != EntryPoint.Kind.FORWARD) {
                o.put("kind", e.kind().key()); // absent: forward (packages before score / draft)
            }
            entries.add(o);
        }
        m.put("entryPoints", entries);
        m.put("weightFallbacks", new java.util.TreeMap<>(weightFallbacks));
        checkpoints.ifPresent(
                c -> {
                    List<Object> parts = new ArrayList<>();
                    for (Part p : c.parts()) {
                        parts.add(json(p));
                    }
                    m.put("checkpoints", parts);
                });
        if (fusedDecode) {
            m.put("fusedDecode", true);
        }
        m.put("weights", json(mf.weights()));
        m.put("state", json(mf.state()));
        return m;
    }

    private static Object json(Part p) {
        Map<String, Object> o = new LinkedHashMap<>();
        switch (p) {
            case Part.Rows r -> o.put("rows", r.slot());
            case Part.Whole w -> o.put("whole", w.slot());
            case Part.ZeroRows z -> o.put("zeroRows", z.rowBytes());
            case Part.Zeros z -> {
                o.put("zeros", z.bytes());
                o.put("checked", z.checked());
                o.put("what", z.what());
            }
            case Part.Positions q -> {
                o.put("positions", q.coordinates());
                o.put("what", q.what());
            }
        }
        return o;
    }

    private static Part part(Map<?, ?> o) throws IOException {
        if (o.get("rows") instanceof String s) {
            return new Part.Rows(s);
        }
        if (o.get("whole") instanceof String s) {
            return new Part.Whole(s);
        }
        if (o.get("zeroRows") instanceof Number n) {
            return new Part.ZeroRows(n.longValue());
        }
        if (o.get("zeros") instanceof Number n) {
            return new Part.Zeros(
                    n.longValue(),
                    Boolean.TRUE.equals(o.get("checked")),
                    String.valueOf(o.get("what")));
        }
        if (o.get("positions") instanceof Number n) {
            return new Part.Positions(n.intValue(), String.valueOf(o.get("what")));
        }
        throw new IOException("unknown checkpoint part " + o);
    }

    private static List<Object> json(List<Slot> slots) {
        List<Object> out = new ArrayList<>();
        for (Slot s : slots) {
            Map<String, Object> o = new LinkedHashMap<>();
            o.put("name", s.name());
            o.put("type", s.type().mlir());
            out.add(o);
        }
        return out;
    }

    private static List<Slot> slots(List<?> json) throws IOException {
        List<Slot> out = new ArrayList<>();
        for (Object e : json) {
            Map<?, ?> o = (Map<?, ?>) e;
            String type = string(o, "type");
            if (!(MlirParser.parseType(type) instanceof TensorType t)) {
                throw new IOException("slot " + o.get("name") + ": not a tensor type: " + type);
            }
            out.add(new Slot(string(o, "name"), t));
        }
        return out;
    }

    private static String string(Map<?, ?> m, String key) throws IOException {
        if (m.get(key) instanceof String s) {
            return s;
        }
        throw new IOException("manifest: no string '" + key + "'");
    }

    private static int integer(Map<?, ?> m, String key) throws IOException {
        if (m.get(key) instanceof Number n) {
            return Math.toIntExact(n.longValue());
        }
        throw new IOException("manifest: no integer '" + key + "'");
    }

    private static List<?> list(Map<?, ?> m, String key) throws IOException {
        if (m.get(key) instanceof List<?> l) {
            return l;
        }
        throw new IOException("manifest: no list '" + key + "'");
    }

    private static void deleteTree(Path dir) {
        if (!Files.exists(dir)) {
            return;
        }
        try (Stream<Path> walk = Files.walk(dir)) {
            for (Path p : walk.sorted(Comparator.reverseOrder()).toList()) {
                Files.deleteIfExists(p);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
