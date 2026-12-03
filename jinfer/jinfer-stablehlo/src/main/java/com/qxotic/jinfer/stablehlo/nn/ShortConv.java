package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.util.List;

/**
 * Causal depthwise convolutions with a rolling state. Mirrors {@code Convolutions.shortConvScan}
 * (LFM2 / LFM3 gated short conv) and the convolution of {@code Convolutions.causalDepthwiseSilu}.
 *
 * <p>State layout is the kernels': {@code [K−1, C]}, the previous {@code K−1} input rows, oldest
 * first; taps are {@code [C, K]} (tap {@code K−1} multiplies the current row).
 */
public final class ShortConv {

    private ShortConv() {}

    /**
     * {@code y[t,c] = Σ_k taps[c,k] · xs[t+k, c]} over {@code xs = concat(state, x)}, accumulated
     * from the oldest tap; the new state is the {@code K−1} rows of {@code xs} ending at row {@code
     * count − 1} of {@code x} (rank-0 {@code i32}, {@code 1 ≤ count ≤ T}, {@code null} = {@code
     * T}). {@code x [T, C]}, {@code taps [C, K]}, {@code state [K−1, C]} → {@code {y, state'}};
     * outputs of rows {@code ≥ count} are meaningless.
     */
    public static Value[] causal(HloBuilder b, Value x, Value taps, Value state, Value count) {
        long t = HloBuilder.dims(x)[0];
        long c = HloBuilder.dims(x)[1];
        int kernel = (int) HloBuilder.dims(taps)[1];
        Value xs = b.concatenate(0, state, x);
        Value sum = null;
        for (int k = 0; k < kernel; k++) {
            Value tap = b.reshape(b.sliceAxis(taps, 1, k, k + 1), c);
            Value term =
                    b.mul(
                            b.sliceAxis(xs, 0, k, k + t),
                            b.broadcastInDim(tap, new long[] {1}, t, c));
            sum = sum == null ? term : b.add(sum, term);
        }
        Value next =
                count == null
                        ? b.sliceAxis(xs, 0, t, t + kernel - 1)
                        : b.dynamicSlice(
                                xs, List.of(count, b.scalar(IntegerType.I32, 0)), kernel - 1, c);
        return new Value[] {sum, next};
    }

    /**
     * LFM's gated short conv ({@code Convolutions.shortConvScan} with 3 parts): {@code packed [T,
     * 3C]} holds {@code B | C_gate | x}; {@code out = C_gate · causal(B · x)}, the state rolling
     * over {@code B · x}. {@code taps [C, K]}, {@code state [K−1, C]} → {@code {out [T, C],
     * state'}}.
     */
    public static Value[] gated(HloBuilder b, Value packed, Value taps, Value state, Value count) {
        long c = HloBuilder.dims(packed)[1] / 3;
        Value bGate = b.sliceAxis(packed, 1, 0, c);
        Value cGate = b.sliceAxis(packed, 1, c, 2 * c);
        Value x = b.sliceAxis(packed, 1, 2 * c, 3 * c);
        Value[] conv = causal(b, b.mul(bGate, x), taps, state, count);
        return new Value[] {b.mul(cGate, conv[0]), conv[1]};
    }
}
