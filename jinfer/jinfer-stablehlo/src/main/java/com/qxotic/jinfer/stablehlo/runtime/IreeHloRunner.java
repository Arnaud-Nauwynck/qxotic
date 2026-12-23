package com.qxotic.jinfer.stablehlo.runtime;

import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.iree.compiler.IreeCompiler;
import com.qxotic.jota.runtime.iree.runtime.DeviceTensor;
import com.qxotic.jota.runtime.iree.runtime.HostTensor;
import com.qxotic.jota.runtime.iree.runtime.IreeDevice;
import com.qxotic.jota.runtime.iree.runtime.IreeElementType;
import com.qxotic.jota.runtime.iree.runtime.IreeModule;
import com.qxotic.jota.runtime.iree.runtime.IreeRuntimeException;
import com.qxotic.jota.runtime.iree.runtime.IreeRuntimeLibrary;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Runs an exported model with IREE ({@code jota-backend-iree}'s public compiler and runtime
 * classes): the whole program, every entry function, is compiled once into one {@code .vmfb}
 * (target and flags from {@link IreeConfig}: {@code llvm-cpu} for the host CPU by default), loaded
 * on the configured HAL driver and called as {@code <module>.<entry>}.
 *
 * <p>{@link #vmfb()} is the ahead-of-time artifact: with the {@link
 * com.qxotic.jinfer.stablehlo.program.ProgramManifest} and the weights it runs without jinfer.
 *
 * <p>Weights are copied once into a 64-byte-aligned host arena and, with a runtime library of shim
 * ABI 2 or later, bound to the device without a copy ({@link IreeDevice#importHost}): a call then
 * passes them as is. An older library copies every weight to a new device buffer on each call
 * (Qwen4-35B: 38 GB per call).
 *
 * <p>With shim ABI 3 or later the state stays on the device too: a call's state outputs are kept as
 * device buffer views and passed to the next call as they are, and its first output is read
 * straight into the caller's arena; host memory is touched only to start a state (zeros, {@link
 * #setState}: copied into buffers IREE owns, since a call may return a state input as is) and to
 * read it ({@link #stateBytes}, {@link #state}). Before, every call copied the whole state in and
 * read it back out into a new {@link Arena#ofAuto()} segment, and dead copies piled up until a GC
 * (Qwen4-35B: ~0.17 GB per call, qxotic-ajj). Only the entry's own inputs (tokens, positions) are
 * copied per call.
 */
public final class IreeHloRunner extends HloRunner {

    private final byte[] vmfb;
    private final IreeDevice device;
    private final IreeModule module;
    private final String prefix;
    private final Arena weightArena = Arena.ofShared();
    private final HostTensor[] weights;

    /** The weights bound to the device, or null without import support. */
    private final DeviceTensor[] resident;

    /** Whether the state lives on the device ({@link #deviceState}) rather than {@link #state}. */
    private final boolean residentState;

    private List<HostTensor> state = new ArrayList<>();
    private List<DeviceTensor> deviceState = new ArrayList<>();
    private final Map<String, Object> description = new LinkedHashMap<>();

    /** Compiles {@code model} with the flags of {@code config} and loads it on its driver. */
    public IreeHloRunner(ExportedModel model, IreeConfig config) {
        this(model, config, null);
    }

    /**
     * As above, keeping compiled modules in {@code cacheDir} (null: none), named after the SHA-256
     * of the compiler's revision, its flags and the program text: a module compiled before is read
     * instead of compiled.
     */
    public IreeHloRunner(ExportedModel model, IreeConfig config, Path cacheDir) {
        super(model);
        IreeCompiler compiler = IreeCompiler.fromConfig(config);
        long t0 = System.nanoTime();
        boolean[] cached = {false};
        this.vmfb = compile(model, compiler, cacheDir, cached);
        compiled((System.nanoTime() - t0) / 1e9, cached[0]);
        IreeRuntimeLibrary lib =
                IreeRuntimeLibrary.open(
                        config.runtimeLibrary()
                                .orElseThrow(
                                        () ->
                                                new IreeRuntimeException(
                                                        "no IREE runtime library: "
                                                                + IreeConfig
                                                                        .runtimeInstallHint())));
        this.device = IreeDevice.create(lib, config.driver());
        description.put("compiler", String.valueOf(compiler.library().path()));
        description.put("compiler_revision", compiler.library().revision());
        description.put("compiler_flags", String.join(" ", compiler.flags()));
        description.put("compiler_global_flags", String.join(" ", compiler.globalFlags()));
        description.put("runtime", String.valueOf(lib.path()));
        description.put("driver", device.uri());
        // local-task sizes its worker pool from the CPU topology; under taskset this is the N the
        // JVM (and jam -t) sees, recorded so the cell says which CPUs the runtime could use
        description.put("available_processors", Runtime.getRuntime().availableProcessors());
        this.module = device.load(vmfb);
        this.prefix = model.program().name().orElse("module") + ".";
        this.weights = new HostTensor[manifest.weights().size()];
        this.allocatorStatistics = lib.supportsStatistics();
        this.resident = lib.supportsImport() ? new DeviceTensor[weights.length] : null;
        this.residentState = resident != null && lib.supportsResidentOutputs();
        description.put("weights_resident", resident != null);
        description.put("state_resident", residentState);
        start();
    }

    /** The compiler (path, revision, flags), the runtime library and the HAL driver. */
    @Override
    public Map<String, Object> describe() {
        return java.util.Collections.unmodifiableMap(description);
    }

    /** The module; {@code cached[0]} set when it was read from {@code cacheDir}. */
    private static byte[] compile(
            ExportedModel model, IreeCompiler compiler, Path cacheDir, boolean[] cached) {
        byte[] source = MlirPrinter.print(model.program()).getBytes(StandardCharsets.UTF_8);
        if (cacheDir == null) {
            return compiler.compile(source).vmfb();
        }
        Path file = cacheDir.resolve(cacheKey(compiler, source) + ".vmfb");
        try {
            if (Files.isRegularFile(file)) {
                cached[0] = true;
                return Files.readAllBytes(file);
            }
            byte[] vmfb = compiler.compile(source).vmfb();
            Files.createDirectories(cacheDir);
            Path tmp = Files.createTempFile(cacheDir, "module", ".tmp");
            try {
                Files.write(tmp, vmfb);
                Files.move(
                        tmp,
                        file,
                        StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } finally {
                Files.deleteIfExists(tmp);
            }
            return vmfb;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static String cacheKey(IreeCompiler compiler, byte[] source) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            md.update(compiler.library().revision().getBytes(StandardCharsets.UTF_8));
            for (String flag : compiler.flags()) {
                md.update((byte) 0);
                md.update(flag.getBytes(StandardCharsets.UTF_8));
            }
            // process-wide options, kept apart from the session flags by a marker byte
            md.update((byte) 2);
            for (String flag : compiler.globalFlags()) {
                md.update((byte) 0);
                md.update(flag.getBytes(StandardCharsets.UTF_8));
            }
            md.update((byte) 1);
            md.update(source);
            return HexFormat.of().formatHex(md.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** The compiled module. */
    public byte[] vmfb() {
        return vmfb.clone();
    }

    static int elementType(ElementType t) {
        if (t.equals(FloatType.F32)) {
            return IreeElementType.FLOAT_32;
        }
        if (t.equals(FloatType.F16)) {
            return IreeElementType.FLOAT_16;
        }
        if (t.equals(FloatType.BF16)) {
            return IreeElementType.BFLOAT_16;
        }
        if (t.equals(IntegerType.I32)) {
            return IreeElementType.SINT_32;
        }
        if (t.equals(IntegerType.I8)) {
            return IreeElementType.SINT_8;
        }
        throw new UnsupportedOperationException("element type " + t.mlir());
    }

    @Override
    protected void bindWeight(int index, Slot slot, MemorySegment data) {
        MemorySegment copy = weightArena.allocate(Math.max(1, data.byteSize()), 64);
        copy = copy.asSlice(0, data.byteSize()).copyFrom(data);
        weights[index] =
                new HostTensor(elementType(slot.type().elementType()), slot.type().dims(), copy);
        if (resident != null) {
            if (resident[index] != null) {
                resident[index].close();
            }
            resident[index] = device.importHost(weights[index]);
        }
    }

    @Override
    protected void resetState() {
        if (residentState) {
            List<DeviceTensor> bound = new ArrayList<>();
            try {
                for (Slot s : manifest.state()) {
                    try (Arena arena = Arena.ofConfined()) {
                        bound.add(device.upload(zeros(s, arena)));
                    }
                }
            } catch (RuntimeException e) {
                close(bound);
                throw e;
            }
            close(deviceState);
            deviceState = bound;
            return;
        }
        List<HostTensor> zeros = new ArrayList<>();
        for (Slot s : manifest.state()) {
            zeros.add(zeros(s, Arena.ofAuto()));
        }
        state = zeros;
    }

    private static HostTensor zeros(Slot s, Arena arena) {
        long bytes = HostData.byteSize(s.type());
        MemorySegment data = arena.allocate(Math.max(1, bytes), 64).asSlice(0, bytes);
        return new HostTensor(elementType(s.type().elementType()), s.type().dims(), data);
    }

    @Override
    protected Object detachState() {
        if (residentState) {
            List<DeviceTensor> s = deviceState;
            deviceState = new ArrayList<>();
            return s;
        }
        List<HostTensor> s = state;
        state = new ArrayList<>();
        return s;
    }

    @Override
    @SuppressWarnings("unchecked")
    protected void attachState(Object s) {
        if (residentState) {
            deviceState = (List<DeviceTensor>) s;
        } else {
            state = (List<HostTensor>) s;
        }
    }

    @Override
    @SuppressWarnings("unchecked")
    protected void releaseState(Object s) {
        if (residentState && s != null) {
            close((List<DeviceTensor>) s);
        }
        // host state: heap / auto arenas, garbage collected
    }

    private static void close(List<DeviceTensor> tensors) {
        for (DeviceTensor t : tensors) {
            t.close();
        }
    }

    @Override
    protected MemorySegment invoke(EntryPoint entry, List<HostArgument> inputs, Arena arena) {
        List<HostTensor> args = new ArrayList<>();
        List<DeviceTensor> bound = new ArrayList<>();
        for (int i = 0; i < weights.length; i++) {
            if (weights[i] == null) {
                throw new IllegalStateException(
                        "weight " + manifest.weights().get(i).name() + " is not bound");
            }
            if (resident != null) {
                bound.add(resident[i]);
            } else {
                args.add(weights[i]);
            }
        }
        if (residentState) {
            bound.addAll(deviceState);
        } else {
            args.addAll(state);
        }
        {
            for (HostArgument a : inputs) {
                args.add(
                        new HostTensor(
                                elementType(a.type().elementType()), a.type().dims(), a.data()));
            }
            long start = STATISTICS ? System.nanoTime() : 0;
            if (residentState) {
                IreeModule.Outputs out = module.call(prefix + entry.function(), bound, args, 0);
                List<DeviceTensor> kept = out.kept();
                MemorySegment first;
                try {
                    first = kept.get(0).read(arena).data();
                } catch (RuntimeException e) {
                    close(kept);
                    throw e;
                }
                kept.get(0).close();
                close(deviceState);
                deviceState = new ArrayList<>(kept.subList(1, kept.size()));
                if (STATISTICS) {
                    logStatistics(entry.function(), System.nanoTime() - start);
                }
                return first;
            }
            List<HostTensor> out = module.call(prefix + entry.function(), bound, args);
            if (STATISTICS) {
                logStatistics(entry.function(), System.nanoTime() - start);
            }
            state = new ArrayList<>(out.subList(1, out.size()));
            MemorySegment first = out.get(0).data();
            return arena.allocate(Math.max(1, first.byteSize()), 64)
                    .asSlice(0, first.byteSize())
                    .copyFrom(first);
        }
    }

    /**
     * {@code -Djinfer.iree.statistics=true}: one stderr line per call with the IREE allocator's
     * live and peak bytes and the process's anonymous RSS, to tell memory the allocator holds from
     * memory held elsewhere (shim ABI 3; ignored before).
     *
     * <p>RssAnon includes the Java heap: a decode allocates a few MiB of garbage per call, so it
     * creeps up while eden touches new pages, across young GCs too when G1 expands the heap, up to
     * {@code -Xmx}. For a leak check use {@code -Xms} = {@code -Xmx} with {@code
     * -XX:+AlwaysPreTouch}.
     */
    private static final boolean STATISTICS = Boolean.getBoolean("jinfer.iree.statistics");

    private final boolean allocatorStatistics;
    private int calls;

    private void logStatistics(String function, long nanos) {
        calls++;
        String allocator = "n/a";
        if (allocatorStatistics) {
            IreeDevice.Statistics s = device.statistics();
            allocator =
                    String.format(
                            "live %.3f GiB host-peak %.3f GiB device-peak %.3f GiB",
                            s.live() / GIB, s.hostPeak() / GIB, s.devicePeak() / GIB);
        }
        System.err.printf(
                "[iree-stats] call %d %s %.3f s allocator %s rss-anon %.3f GiB%n",
                calls, function, nanos / 1e9, allocator, rssAnon() / GIB);
    }

    private static final double GIB = 1L << 30;

    private static long rssAnon() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
                if (line.startsWith("RssAnon:")) {
                    return 1024 * Long.parseLong(line.replaceAll("[^0-9]", ""));
                }
            }
        } catch (IOException | RuntimeException e) {
            // not Linux: report 0
        }
        return 0;
    }

    @Override
    protected MemorySegment stateBytes(int index, Arena arena) {
        if (residentState) {
            return deviceState.get(index).read(arena).data();
        }
        MemorySegment data = state.get(index).data();
        return arena.allocate(Math.max(1, data.byteSize()), 64)
                .asSlice(0, data.byteSize())
                .copyFrom(data);
    }

    @Override
    protected void setState(int index, Slot slot, MemorySegment data) {
        int type = elementType(slot.type().elementType());
        if (residentState) {
            // upload copies before it returns: data stays the caller's
            DeviceTensor t = device.upload(new HostTensor(type, slot.type().dims(), data));
            deviceState.set(index, t).close();
            return;
        }
        MemorySegment copy =
                Arena.ofAuto()
                        .allocate(Math.max(1, data.byteSize()), 64)
                        .asSlice(0, data.byteSize())
                        .copyFrom(data);
        state.set(index, new HostTensor(type, slot.type().dims(), copy));
    }

    @Override
    public List<float[]> state() {
        List<float[]> out = new ArrayList<>();
        if (residentState) {
            for (int i = 0; i < deviceState.size(); i++) {
                try (Arena arena = Arena.ofConfined()) {
                    out.add(
                            HostData.toFloats(
                                    manifest.state().get(i).type().elementType(),
                                    deviceState.get(i).read(arena).data()));
                }
            }
            return out;
        }
        for (int i = 0; i < state.size(); i++) {
            out.add(
                    HostData.toFloats(
                            manifest.state().get(i).type().elementType(), state.get(i).data()));
        }
        return out;
    }

    @Override
    protected void closeBackend() {
        close(deviceState);
        deviceState = new ArrayList<>();
        module.close();
        if (resident != null) {
            for (DeviceTensor r : resident) {
                if (r != null) {
                    r.close();
                }
            }
        }
        device.close();
        weightArena.close();
    }
}
