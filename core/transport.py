"""
Curve Guard — Peer-to-Peer Transport Abstraction Layer.

Provides:
1. `BaseTransport` — Abstract interface for decentralized Unit A <-> Unit B telemetry.
2. `UDPTransport` — Active local UDP socket implementation used in this PoC to mirror
   zero-internet, connectionless peer-to-peer radio links (5001 <-> 5002) with
   real ACK-based round-trip latency (RTT) measurement.
3. `LoRaSerialTransport` — Hardware-ready Sub-GHz LoRa (IN865 MHz, SX1262/RFM95W over UART)
   stub documenting the exact compact 18-byte binary frame and fallback JSON packet layout
   for solar-powered field deployment (with optional apex relay hop).
"""

from __future__ import annotations

import json
import queue
import socket
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class PacketRecord:
    """Immutable telemetry record of a sent or received peer-to-peer packet."""

    direction: str  # "TX" or "RX"
    src_port: int
    dst_port: int
    payload: Dict[str, Any]
    ts_ms: float
    rtt_ms: Optional[float] = None
    size_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": self.direction,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "payload": self.payload,
            "ts_ms": round(self.ts_ms, 2),
            "rtt_ms": round(self.rtt_ms, 3) if self.rtt_ms is not None else None,
            "size_bytes": self.size_bytes,
        }


class BaseTransport(ABC):
    """Abstract peer-to-peer transport interface between roadside units."""

    @abstractmethod
    def start(self, on_message: Optional[Callable[[Dict[str, Any], Tuple[str, int]], None]] = None) -> None:
        """Bind/open transport and start background listener."""

    @abstractmethod
    def send(self, payload: Dict[str, Any], expect_ack: bool = True) -> int:
        """Transmit a packet to the peer node; returns sequence number."""

    @abstractmethod
    def stop(self) -> None:
        """Close transport and terminate listener threads."""

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Return latency and packet count metrics."""


class UDPTransport(BaseTransport):
    """
    Peer-to-peer local UDP transport mirroring zero-internet LoRa communication.

    Each roadside node binds its own UDP port (`127.0.0.1:5001` or `127.0.0.1:5002`)
    and exchanges compact JSON packets directly with its peer. Every non-ACK peer
    packet automatically triggers a lightweight ACK echo so sender-side RTT (ms)
    is genuinely measured on the wire.
    """

    def __init__(
        self,
        unit_id: str,
        bind_host: str,
        bind_port: int,
        peer_host: str,
        peer_port: int,
        history_size: int = 60,
    ) -> None:
        self.unit_id = unit_id
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.peer_host = peer_host
        self.peer_port = peer_port

        self._sock: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._on_message: Optional[Callable[[Dict[str, Any], Tuple[str, int]], None]] = None
        self._on_control: Optional[Callable[[Dict[str, Any]], None]] = None

        self._seq = 0
        self._lock = threading.Lock()
        self._pending_acks: Dict[int, float] = {}
        self._rtt_samples: deque[float] = deque(maxlen=200)
        self._packet_log: deque[PacketRecord] = deque(maxlen=history_size)
        self._tx_count = 0
        self._rx_count = 0
        self._ack_count = 0
        self._inbox: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    def set_control_handler(self, handler: Callable[[Dict[str, Any]], None]) -> None:
        """Register handler for local dashboard control commands (separate from P2P stream)."""
        self._on_control = handler

    def start(self, on_message: Optional[Callable[[Dict[str, Any], Tuple[str, int]], None]] = None) -> None:
        self._on_message = on_message
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Prevent Windows ICMP Port Unreachable (WinError 10054) from killing UDP recvfrom
        if hasattr(socket, "SIO_UDP_CONNRESET"):
            try:
                self._sock.ioctl(socket.SIO_UDP_CONNRESET, False)
            except OSError:
                pass
        self._sock.bind((self.bind_host, self.bind_port))
        self._sock.settimeout(0.25)
        self._running = True
        self._thread = threading.Thread(
            target=self._listen_loop, name=f"udp-{self.unit_id}", daemon=True
        )
        self._thread.start()

    def send(self, payload: Dict[str, Any], expect_ack: bool = True) -> int:
        if not self._sock or not self._running:
            return -1

        now_ms = time.perf_counter() * 1000.0
        with self._lock:
            self._seq += 1
            seq = self._seq
            if expect_ack:
                self._pending_acks[seq] = now_ms

        packet = dict(payload)
        packet["src"] = self.unit_id
        packet["seq"] = seq
        packet["ts_ms"] = round(now_ms, 3)
        packet["wall_ts"] = round(time.time(), 3)

        raw = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        try:
            self._sock.sendto(raw, (self.peer_host, self.peer_port))
        except OSError:
            return -1

        with self._lock:
            self._tx_count += 1
            self._packet_log.append(
                PacketRecord(
                    direction="TX",
                    src_port=self.bind_port,
                    dst_port=self.peer_port,
                    payload=packet,
                    ts_ms=time.time() * 1000.0,
                    rtt_ms=self._rtt_samples[-1] if self._rtt_samples else None,
                    size_bytes=len(raw),
                )
            )
        return seq

    def _send_ack(self, ack_seq: int, orig_ts_ms: float, addr: Tuple[str, int]) -> None:
        if not self._sock or not self._running:
            return
        ack = {
            "type": "ACK",
            "src": self.unit_id,
            "ack_seq": ack_seq,
            "orig_ts_ms": orig_ts_ms,
        }
        raw = json.dumps(ack, separators=(",", ":")).encode("utf-8")
        try:
            self._sock.sendto(raw, addr)
        except OSError:
            pass

    def _listen_loop(self) -> None:
        while self._running and self._sock:
            try:
                data, addr = self._sock.recvfrom(8192)
            except socket.timeout:
                continue
            except ConnectionResetError:
                # Transient ICMP Port Unreachable when peer is starting up
                continue
            except OSError:
                if not self._running:
                    break
                time.sleep(0.05)
                continue

            try:
                msg = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            msg_type = msg.get("type", "")

            # Dashboard control commands are handled out-of-band (not counted as P2P telemetry)
            if msg_type == "DASHBOARD_CTRL":
                if self._on_control:
                    try:
                        self._on_control(msg)
                    except Exception:
                        pass
                continue

            # ACK packets update real measured UDP RTT
            if msg_type == "ACK":
                ack_seq = int(msg.get("ack_seq", -1))
                now_ms = time.perf_counter() * 1000.0
                with self._lock:
                    sent_ms = self._pending_acks.pop(ack_seq, None)
                    if sent_ms is not None:
                        rtt = max(0.01, now_ms - sent_ms)
                        self._rtt_samples.append(rtt)
                        self._ack_count += 1
                        # Backfill RTT onto matching TX record for live ticker display
                        for rec in reversed(self._packet_log):
                            if rec.direction == "TX" and rec.payload.get("seq") == ack_seq:
                                rec.rtt_ms = rtt
                                break
                continue

            # Standard peer-to-peer message from opposite unit
            if "seq" in msg and "ts_ms" in msg:
                self._send_ack(int(msg["seq"]), float(msg["ts_ms"]), addr)

            with self._lock:
                self._rx_count += 1
                self._packet_log.append(
                    PacketRecord(
                        direction="RX",
                        src_port=addr[1],
                        dst_port=self.bind_port,
                        payload=msg,
                        ts_ms=time.time() * 1000.0,
                        rtt_ms=self._rtt_samples[-1] if self._rtt_samples else None,
                        size_bytes=len(data),
                    )
                )

            self._inbox.put(msg)
            if self._on_message:
                try:
                    self._on_message(msg, addr)
                except Exception:
                    pass

    def pop_messages(self) -> List[Dict[str, Any]]:
        """Drain queued peer messages (useful for synchronous polling/tests)."""
        out: List[Dict[str, Any]] = []
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                break
        return out

    def get_recent_packets(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._packet_log)[-limit:]
        return [r.to_dict() for r in items]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            rtts = list(self._rtt_samples)
            tx = self._tx_count
            rx = self._rx_count
            acks = self._ack_count
        avg_rtt = sum(rtts) / len(rtts) if rtts else 0.0
        last_rtt = rtts[-1] if rtts else 0.0
        min_rtt = min(rtts) if rtts else 0.0
        max_rtt = max(rtts) if rtts else 0.0
        return {
            "transport": "UDP_P2P_LOCAL",
            "bind_port": self.bind_port,
            "peer_port": self.peer_port,
            "tx_packets": tx,
            "rx_packets": rx,
            "ack_packets": acks,
            "avg_rtt_ms": round(avg_rtt, 3),
            "last_rtt_ms": round(last_rtt, 3),
            "min_rtt_ms": round(min_rtt, 3),
            "max_rtt_ms": round(max_rtt, 3),
        }

    def stop(self) -> None:
        self._running = False
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class LoRaSerialTransport(BaseTransport):
    """
    Hardware Deployment Stub — Sub-GHz LoRa (IN865 MHz, 865–867 MHz ISM Band, India).

    Designed for drop-in replacement of `UDPTransport` on field edge nodes
    (Raspberry Pi 4 / Jetson Orin Nano + SX1262 / RFM95W LoRa HAT over UART/SPI,
    with optional solar Apex Relay node for steep hairpin rock-face NLOS curves).

    Compact Binary Packet Layout (18 bytes total, ~28 ms Time-on-Air at SF7 / BW 250 kHz):
        Byte 0      : Sync / Magic Header (0xCG -> 0x43)
        Byte 1      : Node ID + Direction Flags
                      bit 7    : 0 = Unit A (Uphill), 1 = Unit B (Downhill)
                      bit 6    : Road mode (0 = hill_single_lane, 1 = flat_single_lane)
                      bit 5    : Fog / 24 GHz Radar Fallback active
                      bits 4-0 : Packet Type (1=VEHICLE_EVENT, 2=STALLED_ALERT, 3=EXIT_CLEAR, 4=HEARTBEAT, 5=ACK)
        Bytes 2-3   : uint16 Sequence Number (big-endian)
        Bytes 4-5   : uint16 Track / Transit ID (big-endian)
        Byte 6      : Vehicle Class Enum (0=none, 1=car, 2=motorcycle, 3=bus, 4=truck)
        Bytes 7-8   : uint16 Speed in tenths of km/h (e.g., 542 -> 54.2 km/h)
        Byte 9      : Risk Flags bitmask (bit0=overspeed, bit1=heavy, bit2=stage1_stall, bit3=stage2_sos)
        Bytes 10-13 : uint32 Epoch timestamp (seconds)
        Bytes 14-15 : uint16 Hop TTL + Apex Relay RSSI metadata
        Bytes 16-17 : uint16 CRC-16/CCITT checksum

    Fallback JSON Layout (for debug serial consoles / LoRaWAN gateway diagnostics):
        {"v":1,"s":"A","q":42,"t":"VEH","c":"truck","k":27.4,"o":0,"m":"H","r":0}
    """

    BINARY_FMT = ">BBHHBHBIIH"  # Illustrative struct spec; exact 18-byte packer below
    PACK_FMT = ">BBHHBHBIHH"    # 1+1+2+2+1+2+1+4+2+2 = 18 bytes
    CLASS_TO_CODE = {"none": 0, "car": 1, "motorcycle": 2, "bus": 3, "truck": 4}
    CODE_TO_CLASS = {v: k for k, v in CLASS_TO_CODE.items()}
    TYPE_TO_CODE = {
        "VEHICLE_EVENT": 1,
        "STALLED_ALERT": 2,
        "EXIT_CLEAR": 3,
        "HEARTBEAT": 4,
        "ACK": 5,
    }

    def __init__(
        self,
        unit_id: str,
        serial_port: str = "/dev/ttyS0",
        baudrate: int = 115200,
        frequency_mhz: float = 865.2,
        spreading_factor: int = 7,
        bandwidth_khz: int = 250,
        use_apex_relay: bool = True,
    ) -> None:
        self.unit_id = unit_id
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.frequency_mhz = frequency_mhz
        self.spreading_factor = spreading_factor
        self.bandwidth_khz = bandwidth_khz
        self.use_apex_relay = use_apex_relay
        self._seq = 0

    @classmethod
    def crc16_ccitt(cls, data: bytes) -> int:
        crc = 0xFFFF
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ 0x1021) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    @classmethod
    def encode_binary_frame(cls, payload: Dict[str, Any], seq: int) -> bytes:
        """Pack a Curve Guard event dict into an 18-byte Sub-GHz LoRa frame."""
        unit_bit = 0x80 if payload.get("src") == "unit_b" else 0x00
        mode_bit = 0x40 if payload.get("road_mode") == "flat_single_lane" else 0x00
        fog_bit = 0x20 if payload.get("fog_mode") else 0x00
        ptype = cls.TYPE_TO_CODE.get(str(payload.get("type", "HEARTBEAT")), 4) & 0x1F
        flags_byte = unit_bit | mode_bit | fog_bit | ptype

        track_id = int(payload.get("track_id", 0)) & 0xFFFF
        vclass = cls.CLASS_TO_CODE.get(str(payload.get("vehicle_class", "none")), 0)
        speed_tenths = int(round(max(0.0, float(payload.get("speed_kmh", 0.0))) * 10.0)) & 0xFFFF

        risk_bits = 0
        if payload.get("is_overspeed"):
            risk_bits |= 0x01
        if payload.get("is_heavy"):
            risk_bits |= 0x02
        if int(payload.get("stall_stage", 0)) >= 1:
            risk_bits |= 0x04
        if int(payload.get("stall_stage", 0)) >= 2:
            risk_bits |= 0x08

        epoch_s = int(time.time()) & 0xFFFFFFFF
        hop_meta = 0x0200  # TTL=2 (allows 1 Apex Relay hop around rock cliff)

        body = struct.pack(
            ">BBHHBHBIH",
            0x43,
            flags_byte,
            seq & 0xFFFF,
            track_id,
            vclass,
            speed_tenths,
            risk_bits,
            epoch_s,
            hop_meta,
        )
        crc = cls.crc16_ccitt(body)
        return body + struct.pack(">H", crc)

    def start(self, on_message: Optional[Callable[[Dict[str, Any], Tuple[str, int]], None]] = None) -> None:
        raise NotImplementedError(
            f"LoRaSerialTransport requires SX1262/RFM95W hardware on {self.serial_port} "
            f"({self.frequency_mhz} MHz, SF{self.spreading_factor}). Use UDPTransport for local PoC."
        )

    def send(self, payload: Dict[str, Any], expect_ack: bool = True) -> int:
        self._seq += 1
        _frame = self.encode_binary_frame(payload, self._seq)
        raise NotImplementedError(
            f"Hardware UART write stubbed (encoded {len(_frame)}-byte IN865 LoRa frame)."
        )

    def stop(self) -> None:
        pass

    def get_stats(self) -> Dict[str, Any]:
        return {
            "transport": "LORA_IN865_STUB",
            "frequency_mhz": self.frequency_mhz,
            "spreading_factor": self.spreading_factor,
            "bandwidth_khz": self.bandwidth_khz,
            "frame_bytes": 18,
            "estimated_toa_ms": 28.4,
            "apex_relay_enabled": self.use_apex_relay,
        }
