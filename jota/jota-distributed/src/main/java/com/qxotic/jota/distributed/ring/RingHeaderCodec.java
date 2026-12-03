package com.qxotic.jota.distributed.ring;

import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.Frame;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.distributed.transport.OutboundChannel;
import com.qxotic.jota.memory.MemoryView;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * The encoded form of a {@link RingHeader}, little-endian, as the opaque header of a {@link
 * Frame#DATA} frame: {@code [u8 version][u8 kind][u16 reserved][i32 startPos][i64 sequenceId][i64
 * microBatch][i32 tokens][i32 outputs]}. A new field (multi-dimensional positions, several
 * sequences per micro-batch) is a new version here, not a transport change.
 */
public final class RingHeaderCodec {

    /** Version of the encoding. */
    public static final int VERSION = 1;

    /** Bytes of an encoded header. */
    public static final int BYTES = 32;

    private RingHeaderCodec() {}

    public static ByteBuffer encode(RingHeader h) {
        ByteBuffer b = ByteBuffer.allocate(BYTES).order(ByteOrder.LITTLE_ENDIAN);
        b.put((byte) VERSION);
        b.put((byte) h.kind().ordinal());
        b.putShort((short) 0);
        b.putInt(h.startPos());
        b.putLong(h.sequenceId());
        b.putLong(h.microBatch());
        b.putInt(h.tokens());
        b.putInt(h.outputs());
        return b.flip();
    }

    /**
     * Decodes the header of {@code frame}.
     *
     * @throws IllegalArgumentException when the frame is not a ring message of this version
     */
    public static RingHeader decode(Frame frame) {
        if (frame.type() != Frame.DATA) {
            throw new IllegalArgumentException(
                    "frame type " + frame.type() + " is not a ring message");
        }
        ByteBuffer b = frame.header();
        if (b.remaining() < 1) {
            throw new IllegalArgumentException("empty ring header");
        }
        int version = Byte.toUnsignedInt(b.get());
        if (version != VERSION) {
            throw new IllegalArgumentException(
                    "ring header version " + version + ", this rank reads version " + VERSION);
        }
        if (b.remaining() != BYTES - 1) {
            throw new IllegalArgumentException(
                    "ring header of " + (b.remaining() + 1) + " bytes, expected " + BYTES);
        }
        RingMessage kind = RingMessage.fromOrdinal(Byte.toUnsignedInt(b.get()));
        b.getShort(); // reserved
        int startPos = b.getInt();
        long sequenceId = b.getLong();
        long microBatch = b.getLong();
        int tokens = b.getInt();
        int outputs = b.getInt();
        return new RingHeader(kind, sequenceId, microBatch, startPos, tokens, outputs);
    }

    /** Sends a control message (no payload or encoded control data). */
    static void send(OutboundChannel out, RingHeader h, byte[] payload) {
        out.send(Frame.DATA, encode(h), payload);
    }

    /** Sends an activation. */
    static void send(OutboundChannel out, RingHeader h, MemoryView<?> payload) {
        out.send(Frame.DATA, encode(h), payload);
    }

    /** Largest payload of a message other than {@link RingMessage#DATA} (nodes, plan, report). */
    public static final long MAX_CONTROL_BYTES = 16L << 20;

    /**
     * Blocks for the next ring message; its payload is still to be consumed from {@code in}.
     *
     * @param maxDataBytes largest {@link RingMessage#DATA} payload this link may carry (the plan's
     *     {@code ChannelPlan.maxBytes}); other messages are bounded by {@link #MAX_CONTROL_BYTES}
     * @throws ChannelClosedException (and closes {@code in}) when a message exceeds its bound or
     *     its header is malformed: nothing after it on the stream can be trusted
     */
    static RingHeader next(InboundChannel in, long maxDataBytes) {
        Frame frame = in.next();
        RingHeader h;
        try {
            h = decode(frame);
        } catch (IllegalArgumentException e) {
            in.close();
            throw new ChannelClosedException(
                    "rank " + in.fromRank() + ": malformed ring message (" + e.getMessage() + ")");
        }
        long max = h.kind() == RingMessage.DATA ? maxDataBytes : MAX_CONTROL_BYTES;
        if (frame.payloadBytes() > max) {
            in.close();
            throw new ChannelClosedException(
                    "rank "
                            + in.fromRank()
                            + ": "
                            + h.kind()
                            + " of "
                            + frame.payloadBytes()
                            + " bytes exceeds the "
                            + max
                            + " bytes this link carries");
        }
        return h;
    }
}
