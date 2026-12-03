package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.Device;
import com.qxotic.jota.DeviceType;
import com.qxotic.jota.Environment;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.ir.tir.KernelStep;
import com.qxotic.jota.ir.tir.ScheduleInputRef;
import com.qxotic.jota.ir.tir.ScheduledOutputRef;
import com.qxotic.jota.ir.tir.ScheduledProgram;
import com.qxotic.jota.ir.tir.TIRCSEPass;
import com.qxotic.jota.ir.tir.TIRConstantFoldingPass;
import com.qxotic.jota.ir.tir.TIRSchedulePass;
import com.qxotic.jota.ir.tir.ValueId;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.ComputeEngine;
import com.qxotic.jota.runtime.isolated.SharedMemoryMappings;
import com.qxotic.jota.runtime.isolated.spi.CallContext;
import com.qxotic.jota.runtime.isolated.spi.IsolatedService;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.tir.StableHloToTirConverter;
import com.qxotic.jota.stablehlo.tir.TirConversion;
import com.qxotic.jota.tensor.Tensor;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Child-side service {@code jota.device}: runs the programs of an {@code isolated} device on the
 * real target device of this child ({@value #TARGET_PROPERTY}, default {@code panama}).
 *
 * <p>A program converted back from StableHLO is a whole graph; a target that compiles whole graphs
 * (capability {@code graph.compilation}: xla, iree) gets it as is, any other one gets the kernel
 * steps jota's own scheduler cuts it into, as a lazily evaluated tensor would.
 *
 * <p>Methods: {@code execute} ({@link ExecuteRequest}, answers an {@link ExecuteRequest.Reply}),
 * {@code fetch} (a kept buffer's bytes, inline or into a shared memory file), {@code release}
 * (handles), {@code buffers} (count and bytes of the kept buffers), {@code target} (the target
 * device id).
 *
 * <p>Kept buffers (phase B): an execution may keep its output here, and copies of the inputs it
 * uploaded, so the parent passes them by handle later. They live until the parent releases them
 * (when its memory is unreachable): this child never evicts one, since a result not read yet exists
 * nowhere else.
 */
public final class DeviceService implements IsolatedService {

    public static final String NAME = "jota.device";

    /** The device the child runs programs on, e.g. {@code panama}, {@code xla}, {@code iree:1}. */
    public static final String TARGET_PROPERTY = "jota.isolated.target";

    /** Message prefix of the error for a key the child does not (or no longer) know. */
    static final String UNKNOWN_PROGRAM = "unknown program ";

    /** Message prefix of the error for a buffer handle the child does not know. */
    static final String UNKNOWN_BUFFER = "unknown buffer ";

    private static final int CACHE_SIZE = 256;

    /** A converted program, with its kernel steps when the target runs kernels, not graphs. */
    private record Prepared(TirConversion conversion, ScheduledProgram schedule) {}

    private final Map<String, Prepared> programs =
            new LinkedHashMap<>(16, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, Prepared> eldest) {
                    return size() > CACHE_SIZE;
                }
            };

    /** The parent's pooled shared memory files, kept mapped between calls. */
    private final SharedMemoryMappings mappings = new SharedMemoryMappings(8);

    private volatile Device target;

    @Override
    public String name() {
        return NAME;
    }

    @Override
    public byte[] invoke(String method, byte[] payload, CallContext context) throws Exception {
        return switch (method) {
            case "execute" -> execute(ExecuteRequest.decode(payload));
            case "fetch" -> fetch(payload);
            case "release" -> {
                release(ChildBuffers.releases(Wire.reader(payload)));
                yield new byte[0];
            }
            case "buffers" -> bufferStats();
            case "target" -> Wire.writer().string(target().toString()).toByteArray();
            default -> throw new UnsupportedOperationException(NAME + "." + method);
        };
    }

    private Device target() {
        Device t = target;
        if (t == null) {
            t = parseDevice(System.getProperty(TARGET_PROPERTY, "panama"));
            if (t.belongsTo(IsolatedRuntimeProvider.ISOLATED)) {
                throw new IllegalStateException(
                        TARGET_PROPERTY + " cannot be the isolated device itself");
            }
            target = t;
        }
        return t;
    }

    static Device parseDevice(String text) {
        String value = text.strip().toLowerCase(Locale.ROOT);
        int colon = value.indexOf(':');
        String type = colon < 0 ? value : value.substring(0, colon);
        int index = colon < 0 ? 0 : Integer.parseInt(value.substring(colon + 1));
        return DeviceType.fromId(type).deviceIndex(index);
    }

    private Prepared program(ExecuteRequest request, Device device) {
        synchronized (programs) {
            Prepared known = programs.get(request.key());
            if (known != null) {
                return known;
            }
        }
        if (request.program() == null) {
            throw new IllegalStateException(UNKNOWN_PROGRAM + request.key());
        }
        String key = IsolatedComputeEngine.sha256(request.program());
        if (!key.equals(request.key())) {
            throw new IllegalArgumentException("program does not match its key " + request.key());
        }
        TirConversion conversion =
                StableHloToTirConverter.convert(
                        PortableArtifact.deserialize(request.program()), "main");
        ScheduledProgram schedule = null;
        if (!Environment.runtimeFor(device).capabilities().contains("graph.compilation")) {
            var optimized =
                    new TIRConstantFoldingPass().run(new TIRCSEPass().run(conversion.graph()));
            schedule = new TIRSchedulePass().run(optimized);
        }
        Prepared prepared = new Prepared(conversion, schedule);
        synchronized (programs) {
            programs.put(key, prepared);
        }
        return prepared;
    }

    private byte[] execute(ExecuteRequest request) {
        release(request.release());
        Device device = target();
        Prepared conversion = program(request, device);
        if (request.shmPath() != null) {
            try (SharedMemoryMappings.Lease shm = mappings.open(Path.of(request.shmPath()))) {
                return run(conversion, device, shm.segment(), request).encode();
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment region = arena.allocate(Math.max(1, request.inline().length), 64);
            MemorySegment.copy(
                    MemorySegment.ofArray(request.inline()), 0, region, 0, request.inline().length);
            ExecuteRequest.Reply reply = run(conversion, device, region, request);
            ExecuteRequest.Slot out = request.output();
            if (out.keep()) {
                return reply.encode();
            }
            byte[] bytes =
                    region.asSlice(out.offset(), out.byteSize()).toArray(ValueLayout.JAVA_BYTE);
            return new ExecuteRequest.Reply(reply.keptInputs(), 0, bytes).encode();
        }
    }

    // ---------------------------------------------------------------- resident buffers

    /** A buffer this child keeps for the parent: a dense row-major array. */
    private record Buffer(MemoryView<?> view, long bytes) {}

    private final Map<Long, Buffer> buffers = new ConcurrentHashMap<>();
    private final AtomicLong nextHandle = new AtomicLong();

    private long keep(MemoryView<?> view) {
        long handle = nextHandle.incrementAndGet();
        buffers.put(handle, new Buffer(view, view.dataType().byteSizeFor(view.shape().size())));
        return handle;
    }

    /** Unknown handles are ignored: a release may be sent again when a call is retried. */
    private void release(long[] handles) {
        for (long h : handles) {
            buffers.remove(h);
        }
    }

    private Buffer buffer(long handle) {
        Buffer b = buffers.get(handle);
        if (b == null) {
            throw new IllegalStateException(UNKNOWN_BUFFER + handle);
        }
        return b;
    }

    /** {@code fetch}: the buffer's bytes, inline or written at the start of a shared file. */
    private byte[] fetch(byte[] payload) {
        Wire.Reader r = Wire.reader(payload);
        long handle = r.i64();
        String shmPath = r.bool() ? r.string() : null;
        release(ChildBuffers.releases(r));
        Buffer b = buffer(handle);
        if (shmPath != null) {
            try (SharedMemoryMappings.Lease shm = mappings.open(Path.of(shmPath))) {
                copyOut(b.view(), shm.segment().asSlice(0, b.bytes()));
                return new byte[0];
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dst = arena.allocate(Math.max(1, b.bytes()), 64).asSlice(0, b.bytes());
            copyOut(b.view(), dst);
            return dst.toArray(ValueLayout.JAVA_BYTE);
        }
    }

    /** {@code buffers}: how many buffers this child holds, and their total size. */
    private byte[] bufferStats() {
        long bytes = 0;
        int count = 0;
        for (Buffer b : buffers.values()) {
            bytes += b.bytes();
            count++;
        }
        return Wire.writer().i32(count).i64(bytes).toByteArray();
    }

    /** Copies a dense view (on any device of this child) into a host segment. */
    @SuppressWarnings("unchecked")
    private static void copyOut(MemoryView<?> view, MemorySegment dst) {
        MemoryDomain<MemorySegment> host = Environment.nativeMemoryDomain();
        MemoryView<MemorySegment> target =
                MemoryView.of(
                        new HostMemory(host.device(), dst),
                        0,
                        view.dataType(),
                        Layout.rowMajor(view.shape()));
        MemoryDomain<Object> srcDomain =
                (MemoryDomain<Object>)
                        Environment.runtimeFor(view.memory().device()).memoryDomain();
        MemoryDomain.copy(srcDomain, (MemoryView<Object>) view, host, target);
    }

    /** A fresh host copy of {@code slice}, owned by this child (the region is not). */
    private static MemoryView<?> hostCopy(MemorySegment slice, ExecuteRequest.Slot slot) {
        MemorySegment copy = Arena.ofAuto().allocate(Math.max(1, slot.byteSize()), 64);
        MemorySegment.copy(slice, 0, copy, 0, slot.byteSize());
        return MemoryView.of(
                new HostMemory(Environment.nativeMemoryDomain().device(), copy),
                0,
                slot.dataType(),
                Layout.rowMajor(Shape.flat(slot.dims())));
    }

    // ---------------------------------------------------------------- execution

    private ExecuteRequest.Reply run(
            Prepared prepared, Device device, MemorySegment region, ExecuteRequest request) {
        TirConversion conversion = prepared.conversion();
        MemoryDomain<MemorySegment> host = Environment.nativeMemoryDomain();
        Device hostDevice = host.device();
        List<MemoryView<?>> arguments = new ArrayList<>(request.inputs().size());
        // memories over the region, which a kept result must not alias
        Set<Object> regionMemories = Collections.newSetFromMap(new IdentityHashMap<>());
        for (ExecuteRequest.Slot slot : request.inputs()) {
            Shape shape = Shape.flat(slot.dims());
            if (!slot.inRegion()) {
                MemoryView<?> view = buffer(slot.handle()).view();
                if (view.dataType() != slot.dataType() || view.shape().size() != slot.elements()) {
                    throw new IllegalStateException(
                            "buffer "
                                    + slot.handle()
                                    + " does not hold "
                                    + slot.dataType()
                                    + shape);
                }
                arguments.add(
                        MemoryView.of(
                                view.memory(),
                                view.byteOffset(),
                                slot.dataType(),
                                Layout.rowMajor(shape)));
                continue;
            }
            HostMemory memory =
                    new HostMemory(hostDevice, region.asSlice(slot.offset(), slot.byteSize()));
            regionMemories.add(memory);
            arguments.add(MemoryView.of(memory, 0, slot.dataType(), Layout.rowMajor(shape)));
        }
        List<Tensor> tensors = new ArrayList<>();
        for (MemoryView<?> view : conversion.bindInputs(arguments, host)) {
            tensors.add(Tensor.of(view));
        }
        MemoryView<?> result =
                Environment.with(
                        Environment.withDefaultDevice(device),
                        () -> {
                            ComputeEngine engine = Environment.computeEngineFor(device);
                            return prepared.schedule() == null
                                    ? engine.execute(conversion.graph(), tensors)
                                    : runSteps(prepared.schedule(), engine, tensors);
                        });
        ExecuteRequest.Slot out = request.output();
        if (result.dataType() != out.dataType() || result.shape().size() != out.elements()) {
            throw new IllegalStateException(
                    "The program produced "
                            + result.dataType()
                            + result.shape()
                            + " where "
                            + out.dataType()
                            + " with "
                            + out.elements()
                            + " elements was expected");
        }
        long outputHandle = 0;
        if (out.keep()) {
            MemoryView<?> kept = result;
            if (!result.isRowMajorContiguous() || regionMemories.contains(result.memory())) {
                MemorySegment copy = Arena.ofAuto().allocate(Math.max(1, out.byteSize()), 64);
                copyOut(result, copy.asSlice(0, out.byteSize()));
                kept =
                        MemoryView.of(
                                new HostMemory(hostDevice, copy),
                                0,
                                out.dataType(),
                                Layout.rowMajor(result.shape()));
            }
            outputHandle = keep(kept);
        } else {
            copyOut(result, region.asSlice(out.offset(), out.byteSize()));
        }
        long[] keptInputs =
                request.inputs().stream()
                        .filter(ExecuteRequest.Slot::keep)
                        .mapToLong(s -> keep(hostCopy(region.asSlice(s.offset(), s.byteSize()), s)))
                        .toArray();
        return new ExecuteRequest.Reply(keptInputs, outputHandle, new byte[0]);
    }

    /** Runs kernel steps in order, as jota's scheduled executor does for a lazy tensor. */
    private static MemoryView<?> runSteps(
            ScheduledProgram schedule, ComputeEngine engine, List<Tensor> inputs) {
        Map<ValueId, MemoryView<?>> produced = new HashMap<>();
        for (KernelStep step : schedule.steps()) {
            List<Tensor> stepInputs = new ArrayList<>(step.inputs().size());
            for (ScheduleInputRef ref : step.inputs()) {
                stepInputs.add(
                        switch (ref) {
                            case ScheduleInputRef.TensorInputRef in -> inputs.get(in.inputId());
                            case ScheduleInputRef.ScalarInputRef in -> inputs.get(in.inputId());
                            case ScheduleInputRef.ProducedValueRef v ->
                                    Tensor.of(produced(produced, v.valueId()));
                        });
            }
            produced.put(step.output(), engine.execute(step.graph(), stepInputs));
        }
        return switch (schedule.output()) {
            case ScheduledOutputRef.ValueOutput v -> produced(produced, v.valueId());
            case ScheduledOutputRef.TensorInputOutput in -> inputs.get(in.inputId()).materialize();
            case ScheduledOutputRef.ScalarInputOutput in -> inputs.get(in.inputId()).materialize();
        };
    }

    private static MemoryView<?> produced(Map<ValueId, MemoryView<?>> produced, ValueId id) {
        MemoryView<?> view = produced.get(id);
        if (view == null) {
            throw new IllegalStateException("Missing produced value for " + id);
        }
        return view;
    }
}
