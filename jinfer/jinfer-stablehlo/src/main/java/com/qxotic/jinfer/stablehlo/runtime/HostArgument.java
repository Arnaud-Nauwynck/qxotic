package com.qxotic.jinfer.stablehlo.runtime;

import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

/**
 * One non-state argument of an entry call (token ids, positions, embedding rows…): its type and its
 * data, dense row-major, borrowed for the call.
 */
public record HostArgument(TensorType type, MemorySegment data) {

    public HostArgument {
        if (data.byteSize() != HostData.byteSize(type)) {
            throw new IllegalArgumentException(
                    data.byteSize() + " bytes for an argument of type " + type.mlir());
        }
    }

    /** An i32 tensor of {@code dims} holding {@code values}. */
    public static HostArgument i32(Arena arena, int[] values, long... dims) {
        return new HostArgument(
                TensorType.of(IntegerType.I32, dims), HostData.fromInts(arena, values));
    }

    /** A rank-0 i32. */
    public static HostArgument scalar(Arena arena, int value) {
        return i32(arena, new int[] {value});
    }
}
