package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.DataType;
import java.util.List;

/** The data types an {@code isolated} device can pass to its child, by {@link DataType#name()}. */
final class WireTypes {

    private static final List<DataType> TYPES =
            List.of(
                    DataType.BOOL,
                    DataType.I8,
                    DataType.I16,
                    DataType.I32,
                    DataType.I64,
                    DataType.FP16,
                    DataType.BF16,
                    DataType.FP32,
                    DataType.FP64);

    private WireTypes() {}

    static boolean isSupported(DataType type) {
        return TYPES.contains(type);
    }

    static String name(DataType type) {
        if (!isSupported(type)) {
            throw new IllegalArgumentException("The isolated device does not support " + type);
        }
        return type.name();
    }

    static DataType of(String name) {
        for (DataType type : TYPES) {
            if (type.name().equals(name)) {
                return type;
            }
        }
        throw new IllegalArgumentException("Unknown data type on the wire: " + name);
    }
}
