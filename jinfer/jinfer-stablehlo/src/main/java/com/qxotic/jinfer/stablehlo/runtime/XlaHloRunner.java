package com.qxotic.jinfer.stablehlo.runtime;

import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.runtime.xla.XlaClientOptions;
import com.qxotic.jota.runtime.xla.XlaPrograms;
import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBuffer;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBufferType;
import com.qxotic.jota.runtime.xla.pjrt.PjrtClient;
import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import com.qxotic.jota.runtime.xla.pjrt.PjrtLoadedExecutable;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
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
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Runs an exported model on XLA through a PJRT plugin ({@code jota-backend-xla}'s public {@code
 * pjrt} bindings): one executable per entry function (the entry renamed {@code @main}, sent as a
 * portable artifact at the plugin's StableHLO version), weights uploaded once, state kept on the
 * device (the state outputs of a call are the state inputs of the next, no host copy).
 *
 * <p>Compiled executables can be kept in a directory ({@code cacheDir}), keyed by the SHA-256 of
 * the program sent and of the plugin's identity; XLA compiles of large models take long.
 *
 * <p>State is updated in place: the program marks each state argument {@code tf.aliasing_output},
 * and PJRT donates such arguments by default (no {@code non_donatable_input_indices} in the execute
 * options), so a call writes its new KV caches and recurrent states into the buffers of the old
 * ones, which it deletes ({@code XlaHloRunnerTest}).
 */
public final class XlaHloRunner extends HloRunner {

    private final PjrtApi api;
    private final Map<String, Object> clientOptions;
    private final PjrtClient client;
    private final PjrtDevice device;
    private final Map<String, PjrtLoadedExecutable> executables = new LinkedHashMap<>();
    private final PjrtBuffer[] weights;
    private List<PjrtBuffer> state = new ArrayList<>();

    /**
     * Compiles every entry of {@code model} for the first device of {@code api}'s plugin; {@code
     * cacheDir} may be null (no disk cache).
     */
    /** The PJRT plugin: library, PJRT C API version, platform and the plugin's attributes. */
    @Override
    public Map<String, Object> describe() {
        Map<String, Object> d = new LinkedHashMap<>();
        d.put("plugin", String.valueOf(api.library()));
        d.put("pjrt_api", api.version());
        d.put("platform", client.platformName() + " " + client.platformVersion());
        d.put("devices", client.devices().size());
        // the CPU plugin has no thread-count option: its intra-op pool follows the process
        // affinity, which availableProcessors reflects (the matrix pins it with taskset)
        d.put("available_processors", Runtime.getRuntime().availableProcessors());
        d.put(
                "client_options",
                clientOptions.isEmpty()
                        ? "none (the plugin's defaults)"
                        : XlaClientOptions.describe(clientOptions));
        Map<String, Object> attributes = new LinkedHashMap<>();
        api.attributes()
                .forEach(
                        (k, v) ->
                                attributes.put(
                                        k,
                                        v instanceof long[] a
                                                ? Arrays.toString(a)
                                                : String.valueOf(v)));
        d.put("attributes", attributes);
        return d;
    }

    public XlaHloRunner(ExportedModel model, PjrtApi api, Path cacheDir) {
        this(model, api, cacheDir, Map.of());
    }

    /**
     * As {@link #XlaHloRunner(ExportedModel, PjrtApi, Path)}, with PJRT client create options
     * ({@code jota.xla.client.options}, parsed by {@link XlaClientOptions#parse}): the GPU plugins
     * take {@code preallocate}, {@code memory_fraction}, {@code visible_devices}, ...; the CPU
     * plugin has no thread-count option.
     */
    public XlaHloRunner(
            ExportedModel model, PjrtApi api, Path cacheDir, Map<String, Object> clientOptions) {
        super(model);
        this.api = api;
        this.clientOptions =
                java.util.Collections.unmodifiableMap(new LinkedHashMap<>(clientOptions));
        this.client =
                clientOptions.isEmpty()
                        ? PjrtClient.create(api)
                        : PjrtClient.create(api, clientOptions);
        this.device = client.devices().get(0);
        this.weights = new PjrtBuffer[manifest.weights().size()];
        StableHloVersion target = XlaPrograms.target(api);
        byte[] options = CompileOptions.singleDevice(device.id());
        for (EntryPoint e : manifest.entryPoints()) {
            byte[] code =
                    XlaPrograms.encode(
                            model.entryProgram(e.function()), XlaPrograms.Format.PORTABLE, target);
            executables.put(e.function(), compile(api, code, options, cacheDir));
        }
        start();
    }

    private PjrtLoadedExecutable compile(PjrtApi api, byte[] code, byte[] options, Path cacheDir) {
        long t0 = System.nanoTime();
        if (cacheDir == null) {
            PjrtLoadedExecutable exe = client.compile(code, XlaPrograms.PJRT_FORMAT, options);
            compiled((System.nanoTime() - t0) / 1e9, false);
            return exe;
        }
        Path file = cacheDir.resolve(cacheKey(api, code, options) + ".xla");
        try {
            if (Files.isRegularFile(file)) {
                PjrtLoadedExecutable exe = client.deserialize(Files.readAllBytes(file), options);
                compiled((System.nanoTime() - t0) / 1e9, true);
                return exe;
            }
            PjrtLoadedExecutable exe = client.compile(code, XlaPrograms.PJRT_FORMAT, options);
            compiled((System.nanoTime() - t0) / 1e9, false);
            Files.createDirectories(cacheDir);
            Path tmp = Files.createTempFile(cacheDir, "exe", ".tmp");
            Files.write(tmp, exe.serialize());
            Files.move(tmp, file, StandardCopyOption.ATOMIC_MOVE);
            return exe;
        } catch (IOException ex) {
            throw new UncheckedIOException(ex);
        }
    }

    private static String cacheKey(PjrtApi api, byte[] code, byte[] options) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            Path lib = api.library().toAbsolutePath();
            String plugin = lib + "|" + api.version();
            try {
                plugin += "|" + Files.size(lib) + "|" + Files.getLastModifiedTime(lib).toMillis();
            } catch (IOException ignored) {
                // identity without size / mtime
            }
            md.update(plugin.getBytes(StandardCharsets.UTF_8));
            md.update(code);
            md.update(options);
            return HexFormat.of().formatHex(md.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    static PjrtBufferType bufferType(ElementType t) {
        if (t.equals(FloatType.F32)) {
            return PjrtBufferType.F32;
        }
        if (t.equals(FloatType.F16)) {
            return PjrtBufferType.F16;
        }
        if (t.equals(FloatType.BF16)) {
            return PjrtBufferType.BF16;
        }
        if (t.equals(IntegerType.I32)) {
            return PjrtBufferType.S32;
        }
        if (t.equals(IntegerType.I8)) {
            return PjrtBufferType.S8;
        }
        throw new UnsupportedOperationException("element type " + t.mlir());
    }

    private PjrtBuffer upload(ElementType t, MemorySegment data, long[] dims) {
        return client.bufferFromHost(data, bufferType(t), dims, device);
    }

    @Override
    protected void bindWeight(int index, Slot slot, MemorySegment data) {
        if (weights[index] != null) {
            weights[index].close();
        }
        weights[index] = upload(slot.type().elementType(), data, slot.type().dims());
    }

    @Override
    protected void resetState() {
        state.forEach(PjrtBuffer::close);
        state.clear();
        try (Arena arena = Arena.ofConfined()) {
            for (Slot s : manifest.state()) {
                MemorySegment zeros = arena.allocate(Math.max(1, HostData.byteSize(s.type())), 64);
                state.add(
                        upload(
                                s.type().elementType(),
                                zeros.asSlice(0, HostData.byteSize(s.type())),
                                s.type().dims()));
            }
        }
    }

    @Override
    protected Object detachState() {
        List<PjrtBuffer> s = state;
        state = new ArrayList<>();
        return s;
    }

    @Override
    @SuppressWarnings("unchecked")
    protected void attachState(Object s) {
        state.forEach(PjrtBuffer::close);
        state = (List<PjrtBuffer>) s;
    }

    @Override
    @SuppressWarnings("unchecked")
    protected void releaseState(Object s) {
        ((List<PjrtBuffer>) s).forEach(PjrtBuffer::close);
    }

    @Override
    protected MemorySegment invoke(EntryPoint entry, List<HostArgument> inputs, Arena arena) {
        for (int i = 0; i < weights.length; i++) {
            if (weights[i] == null) {
                throw new IllegalStateException(
                        "weight " + manifest.weights().get(i).name() + " is not bound");
            }
        }
        List<PjrtBuffer> scalars = new ArrayList<>();
        try {
            for (HostArgument a : inputs) {
                scalars.add(upload(a.type().elementType(), a.data(), a.type().dims()));
            }
            List<PjrtBuffer> args = new ArrayList<>(List.of(weights));
            args.addAll(state);
            args.addAll(scalars);
            List<PjrtBuffer> out = executables.get(entry.function()).execute(args);
            // donated: the old state handles are deleted on the device, only the handles remain
            state.forEach(PjrtBuffer::close);
            state.clear();
            state.addAll(out.subList(1, out.size()));
            try (PjrtBuffer first = out.get(0)) {
                return first.toHost(arena);
            }
        } finally {
            scalars.forEach(PjrtBuffer::close);
        }
    }

    @Override
    protected MemorySegment stateBytes(int index, Arena arena) {
        return state.get(index).toHost(arena);
    }

    @Override
    protected void setState(int index, Slot slot, MemorySegment data) {
        PjrtBuffer fresh = upload(slot.type().elementType(), data, slot.type().dims());
        state.set(index, fresh).close();
    }

    @Override
    public List<float[]> state() {
        List<float[]> out = new ArrayList<>();
        try (Arena arena = Arena.ofConfined()) {
            for (int i = 0; i < state.size(); i++) {
                out.add(
                        HostData.toFloats(
                                manifest.state().get(i).type().elementType(),
                                state.get(i).toHost(arena)));
            }
        }
        return out;
    }

    @Override
    protected void closeBackend() {
        state.forEach(PjrtBuffer::close);
        state.clear();
        for (PjrtBuffer w : weights) {
            if (w != null) {
                w.close();
            }
        }
        executables.values().forEach(PjrtLoadedExecutable::close);
        executables.clear();
        client.close();
    }
}
