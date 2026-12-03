package com.qxotic.jinfer.stablehlo.runtime;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;

import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Interpreter;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs an exported model on {@code jota-stablehlo}'s pure-Java interpreter: the reference the
 * native runners are compared with, for small configurations only (no fusion, no SIMD).
 */
public final class InterpreterHloRunner extends HloRunner {

    private final Object[] weights;
    private List<Object> state = new ArrayList<>();

    public InterpreterHloRunner(ExportedModel model) {
        super(model);
        this.weights = new Object[manifest.weights().size()];
        start();
    }

    private static Tensor tensor(TensorType type, byte[] bytes) {
        return Tensor.of(new DenseElementsAttr(type, bytes, false));
    }

    @Override
    protected void bindWeight(int index, Slot slot, MemorySegment data) {
        weights[index] = tensor(slot.type(), data.toArray(JAVA_BYTE));
    }

    @Override
    protected void resetState() {
        List<Object> zeros = new ArrayList<>();
        for (Slot s : manifest.state()) {
            zeros.add(tensor(s.type(), new byte[Math.toIntExact(HostData.byteSize(s.type()))]));
        }
        state = zeros;
    }

    @Override
    protected Object detachState() {
        List<Object> s = state;
        state = new ArrayList<>();
        return s;
    }

    @Override
    @SuppressWarnings("unchecked")
    protected void attachState(Object s) {
        state = (List<Object>) s;
    }

    @Override
    protected void releaseState(Object s) {
        // heap / auto arenas: garbage collected
    }

    @Override
    protected MemorySegment invoke(EntryPoint entry, List<HostArgument> inputs, Arena arena) {
        List<Object> args = new ArrayList<>(List.of(weights));
        args.addAll(state);
        for (HostArgument a : inputs) {
            args.add(tensor(a.type(), a.data().toArray(JAVA_BYTE)));
        }
        List<Object> out = Interpreter.run(model.program(), entry.function(), args);
        state = new ArrayList<>(out.subList(1, out.size()));
        return bytes(out.get(0), arena);
    }

    private static float[] floats(Object tensor) {
        DenseElementsAttr d = ((Tensor) tensor).toDense();
        float[] out = new float[Math.toIntExact(d.numElements())];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) d.getDouble(i);
        }
        return out;
    }

    @Override
    protected MemorySegment stateBytes(int index, Arena arena) {
        return bytes(state.get(index), arena);
    }

    private static MemorySegment bytes(Object tensor, Arena arena) {
        DenseElementsAttr d = ((Tensor) tensor).toDense();
        byte[] bytes = d.rawData();
        if (d.isSplat()) {
            int n = Math.toIntExact(d.numElements()), w = bytes.length;
            byte[] full = new byte[n * w];
            for (int i = 0; i < n; i++) {
                System.arraycopy(bytes, 0, full, i * w, w);
            }
            bytes = full;
        }
        return arena.allocate(Math.max(1, bytes.length), 64)
                .asSlice(0, bytes.length)
                .copyFrom(MemorySegment.ofArray(bytes));
    }

    @Override
    protected void setState(int index, Slot slot, MemorySegment data) {
        state.set(index, tensor(slot.type(), data.toArray(JAVA_BYTE)));
    }

    @Override
    public List<float[]> state() {
        return state.stream().map(InterpreterHloRunner::floats).toList();
    }

    @Override
    protected void closeBackend() {}
}
