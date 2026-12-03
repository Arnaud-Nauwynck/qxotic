package com.qxotic.jota.distributed.ring;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.Frame;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.memory.MemoryView;
import java.nio.ByteBuffer;
import org.junit.jupiter.api.Test;

class RingHeaderCodecTest {

    @Test
    void roundTrips() {
        RingHeader h = new RingHeader(RingMessage.DATA, 1L << 40, 7, 123, 64, 1);
        ByteBuffer encoded = RingHeaderCodec.encode(h);
        assertEquals(RingHeaderCodec.BYTES, encoded.remaining());
        assertEquals(h, RingHeaderCodec.decode(new Frame(Frame.DATA, encoded, 0)));
        for (RingMessage kind : RingMessage.values()) {
            RingHeader c = RingHeader.control(kind, 3);
            assertEquals(
                    c, RingHeaderCodec.decode(new Frame(Frame.DATA, RingHeaderCodec.encode(c), 0)));
        }
    }

    @Test
    void anotherVersionIsRefusedByName() {
        ByteBuffer encoded = RingHeaderCodec.encode(RingHeader.control(RingMessage.OPEN, 1));
        encoded.put(0, (byte) 2);
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> RingHeaderCodec.decode(new Frame(Frame.DATA, encoded, 0)));
        assertTrue(e.getMessage().contains("version 2"), e.getMessage());
    }

    @Test
    void otherFramesAreNotRingMessages() {
        ByteBuffer encoded = RingHeaderCodec.encode(RingHeader.control(RingMessage.OPEN, 1));
        assertThrows(
                IllegalArgumentException.class,
                () -> RingHeaderCodec.decode(new Frame(5, encoded, 0)));
        ByteBuffer truncated = encoded.limit(RingHeaderCodec.BYTES - 4);
        assertThrows(
                IllegalArgumentException.class,
                () -> RingHeaderCodec.decode(new Frame(Frame.DATA, truncated, 0)));
    }

    @Test
    void messagesAreBoundedByKindBeforeTheirPayloadIsRead() {
        FakeIn data = new FakeIn(RingHeader.control(RingMessage.DATA, 1), 4096);
        assertEquals(RingMessage.DATA, RingHeaderCodec.next(data, 4096).kind());
        assertFalse(data.closed);

        FakeIn tooMuch = new FakeIn(RingHeader.control(RingMessage.DATA, 1), 4097);
        ChannelClosedException e =
                assertThrows(
                        ChannelClosedException.class, () -> RingHeaderCodec.next(tooMuch, 4096));
        assertTrue(e.getMessage().contains("DATA of 4097 bytes exceeds the 4096"), e.getMessage());
        assertTrue(tooMuch.closed);

        long control = RingHeaderCodec.MAX_CONTROL_BYTES;
        FakeIn plan = new FakeIn(RingHeader.control(RingMessage.PLAN, 0), control);
        assertEquals(RingMessage.PLAN, RingHeaderCodec.next(plan, 0).kind());
        FakeIn hugePlan = new FakeIn(RingHeader.control(RingMessage.PLAN, 0), control + 1);
        assertThrows(ChannelClosedException.class, () -> RingHeaderCodec.next(hugePlan, 0));
        assertTrue(hugePlan.closed);
    }

    @Test
    void aMalformedRingHeaderClosesTheLink() {
        ByteBuffer encoded = RingHeaderCodec.encode(RingHeader.control(RingMessage.OPEN, 1));
        encoded.put(0, (byte) 9);
        FakeIn in = new FakeIn(new Frame(Frame.DATA, encoded, 0));
        ChannelClosedException e =
                assertThrows(ChannelClosedException.class, () -> RingHeaderCodec.next(in, 0));
        assertTrue(e.getMessage().contains("malformed ring message"), e.getMessage());
        assertTrue(in.closed);
    }

    /** Delivers one frame; payload methods are never reached by these tests. */
    private static final class FakeIn implements InboundChannel {
        private final Frame frame;
        boolean closed;

        FakeIn(RingHeader h, long payloadBytes) {
            this(new Frame(Frame.DATA, RingHeaderCodec.encode(h), payloadBytes));
        }

        FakeIn(Frame frame) {
            this.frame = frame;
        }

        @Override
        public int fromRank() {
            return 2;
        }

        @Override
        public Frame next() {
            return frame;
        }

        @Override
        public void readPayload(MemoryView<?> destination) {
            throw new AssertionError();
        }

        @Override
        public byte[] readPayloadBytes() {
            throw new AssertionError();
        }

        @Override
        public void skipPayload() {
            throw new AssertionError();
        }

        @Override
        public void close() {
            closed = true;
        }
    }
}
