#!/usr/bin/env python3
"""Convert a PCAP file to streaming JSON containing TLS session packets.

The script uses ``tcp_sessions_ext.TCPSessionExtractor`` to identify TCP/TLS
sessions.  Each packet entry is written on one physical JSON line and contains
the TLS record-layer content type(s) carried by that TCP payload and its size
in bytes. TLS records split across multiple TCP packets are tracked across
packet boundaries.

Example:
    python ingest_pcap.py capture.pcap --label negative --max-sessions 100 --seed 42 -o sample.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO

from session_labels import LABELS

try:
    from tcp_sessions_ext import TCPSessionExtractor
except ImportError as exc:  # pragma: no cover - depends on the local build
    raise SystemExit(
        "Could not import tcp_sessions_ext. Build it in this environment with "
        "`python setup.py build_ext --inplace`."
    ) from exc


TLS_CONTENT_TYPE_NAMES = {
    20: "change_cipher_spec",
    21: "alert",
    22: "handshake",
    23: "application_data",
}


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a PCAP to a streaming JSON document of TLS sessions. "
            "Each emitted packet carries bytes from a recognized TLS record."
        )
    )
    parser.add_argument("pcap", type=Path, help="input PCAP file")
    parser.add_argument(
        "--label",
        choices=LABELS,
        required=True,
        help="label to write on every session from this capture",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=(
            "output JSON file (default: <pcap-stem>.tls_sessions.json); "
            "use - for stdout"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing output file",
    )
    parser.add_argument(
        "--max-sessions",
        type=nonnegative_int,
        default=0,
        metavar="N",
        help="randomly sample up to N complete TLS sessions without replacement (0 is unlimited)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="repeat the same random sample for a given capture and extractor settings",
    )
    parser.add_argument(
        "--max-session-duration",
        type=nonnegative_float,
        default=0,
        metavar="SECONDS",
        help="close a session after this duration; 0 is unlimited (default: 0)",
    )
    parser.add_argument(
        "--stale-session-timeout",
        type=nonnegative_float,
        default=0,
        metavar="SECONDS",
        help="purge a stale session after this duration; 0 disables (default: 0)",
    )
    parser.add_argument(
        "--max-packets-per-direction",
        type=nonnegative_int,
        default=0,
        metavar="COUNT",
        help="maximum stored payload packets per direction; 0 is unlimited",
    )
    parser.add_argument(
        "--max-session-packets",
        type=nonnegative_int,
        default=0,
        metavar="COUNT",
        help="close a session after this many stored packets; 0 is unlimited",
    )
    parser.add_argument(
        "--min-packets-per-direction",
        type=nonnegative_int,
        default=2,
        metavar="COUNT",
        help="minimum stored payload packets required in each direction (default: 2)",
    )
    return parser.parse_args(argv)


def content_type_entry(value: int) -> dict[str, int | str]:
    return {
        "value": value,
        "name": TLS_CONTENT_TYPE_NAMES.get(value, "unknown"),
    }


def packet_content_types(
    payload_packets: list[tuple[float, bytes]],
) -> list[list[int]]:
    """Map sequential TCP payloads to the TLS records whose bytes they carry.

    The extension returns de-duplicated payload packets in capture order. This
    small record-layer state machine follows TLS record lengths so that packets
    containing only the continuation of a record still receive its content
    type. Before the first record (or after a capture gap), it scans for the
    next valid TLS header using the same type/version constraints as the C++
    module.
    """
    labels: list[list[int]] = [[] for _ in payload_packets]
    header_bytes: list[tuple[int, int]] = []
    current_content_type: int | None = None
    record_bytes_remaining = 0

    def add_label(packet_index: int, content_type: int) -> None:
        if content_type not in labels[packet_index]:
            labels[packet_index].append(content_type)

    for packet_index, (_, payload) in enumerate(payload_packets):
        offset = 0
        while offset < len(payload):
            if record_bytes_remaining:
                assert current_content_type is not None
                add_label(packet_index, current_content_type)
                consumed = min(record_bytes_remaining, len(payload) - offset)
                offset += consumed
                record_bytes_remaining -= consumed
                if record_bytes_remaining == 0:
                    current_content_type = None
                continue

            # Accumulate a TLS header, which itself may cross packet boundaries.
            header_bytes.append((payload[offset], packet_index))
            offset += 1
            if len(header_bytes) < 5:
                continue

            content_type = header_bytes[0][0]
            version = (header_bytes[1][0] << 8) | header_bytes[2][0]
            if content_type not in TLS_CONTENT_TYPE_NAMES or not 0x0301 <= version <= 0x0304:
                # Not a TLS header at this position. Slide forward one byte to
                # find the next record after pre-TLS data or a capture gap.
                header_bytes.pop(0)
                continue

            record_length = (header_bytes[3][0] << 8) | header_bytes[4][0]
            for _, header_packet_index in header_bytes:
                add_label(header_packet_index, content_type)
            header_bytes.clear()
            current_content_type = content_type
            record_bytes_remaining = record_length
            if record_bytes_remaining == 0:
                current_content_type = None

    return labels


def session_packets(session: Any) -> list[dict[str, Any]]:
    """Return TLS packets from both directions in chronological order."""
    packets: list[dict[str, Any]] = []

    directional_packets = (
        (
            "client_to_server",
            session.client_to_server_packets,
        ),
        (
            "server_to_client",
            session.server_to_client_packets,
        ),
    )

    for direction, payload_packets in directional_packets:
        content_types_by_packet = packet_content_types(payload_packets)
        for (timestamp, payload), content_types in zip(
            payload_packets, content_types_by_packet, strict=True
        ):
            # Ignore pre-TLS payload or bytes that could not be associated with
            # a record because the capture is incomplete.
            if not content_types:
                continue

            packets.append(
                {
                    "timestamp": timestamp,
                    "relative_time": timestamp - session.start_time,
                    "direction": direction,
                    "tls_record_content_types": [
                        content_type_entry(int(value)) for value in content_types
                    ],
                    "packet_size": len(payload),
                }
            )

    packets.sort(key=lambda packet: packet["timestamp"])
    for packet_index, packet in enumerate(packets, start=1):
        packet["packet_index"] = packet_index
    return packets


def write_session(
    stream: TextIO,
    session: Any,
    session_id: int,
    *,
    label: str,
    leading_comma: bool,
) -> int:
    packets = session_packets(session)
    if leading_comma:
        stream.write(",\n")

    stream.write("    {\n")
    fields = (
        ("session_id", session_id),
        ("label", label),
        ("client", {"ip": session.client_ip, "port": session.client_port}),
        ("server", {"ip": session.server_ip, "port": session.server_port}),
        ("start_time", session.start_time),
        ("end_time", session.end_time),
        ("duration", session.duration),
        ("ended_with_fin", session.ended_with_fin),
        ("ended_with_rst", session.ended_with_rst),
        ("tcp_payload_packet_count", session.total_packets),
        ("tls_packet_count", len(packets)),
    )
    for name, value in fields:
        stream.write(f"      {json.dumps(name)}: {json.dumps(value)},\n")

    stream.write('      "packets": [')
    if packets:
        stream.write("\n")
        for index, packet in enumerate(packets):
            if index:
                stream.write(",\n")
            # Intentionally keep one TLS packet per physical output line.
            stream.write("        " + json.dumps(packet, separators=(",", ":")))
        stream.write("\n      ")
    stream.write("]\n    }")
    return len(packets)


def select_sessions(
    extractor: Iterable[Any], max_sessions: int, seed: int | None
) -> Iterator[tuple[int, Any]]:
    sessions = enumerate(extractor, start=1)
    if max_sessions == 0:
        yield from sessions
        return

    # Reservoir sampling gives each session the same chance in one pass.
    rng = random.Random(seed)
    sample: list[tuple[int, Any]] = []
    for session_id, session in sessions:
        if session_id <= max_sessions:
            sample.append((session_id, session))
        else:
            slot = rng.randrange(session_id)
            if slot < max_sessions:
                sample[slot] = (session_id, session)

    # Preserve the IDs and order from an unlimited export.
    yield from sorted(sample, key=lambda entry: entry[0])


def write_json(
    stream: TextIO,
    pcap: Path,
    extractor: Any,
    label: str,
    max_sessions: int = 0,
    seed: int | None = None,
) -> tuple[int, int]:
    stream.write("{\n")
    stream.write('  "format": "tls-session-packets-v1",\n')
    stream.write('  "sessions": [\n')

    session_count = 0
    tls_packet_count = 0
    for session_id, session in select_sessions(extractor, max_sessions, seed):
        session_count += 1
        tls_packet_count += write_session(
            stream,
            session,
            session_id,
            label=label,
            leading_comma=session_count > 1,
        )

    stream.write("\n  ],\n")
    stream.write(
        '  "extractor_stats": '
        + json.dumps(dict(extractor.stats), sort_keys=True)
        + "\n}\n"
    )
    return session_count, tls_packet_count


def default_output_path(pcap: Path) -> Path:
    return pcap.with_name(f"{pcap.stem}.tls_sessions.json")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pcap = args.pcap.expanduser()
    if not pcap.is_file():
        raise SystemExit(f"Input PCAP does not exist or is not a file: {pcap}")

    extractor = TCPSessionExtractor(
        pcap_path=str(pcap),
        show_progress=False,
        max_session_duration_sec=args.max_session_duration,
        stale_session_timeout_sec=args.stale_session_timeout,
        max_packets_per_session=args.max_packets_per_direction,
        max_session_packets=args.max_session_packets,
        min_packets_per_direction=args.min_packets_per_direction,
    )

    output_arg = args.output
    if output_arg is not None and str(output_arg) == "-":
        session_count, packet_count = write_json(
            sys.stdout, pcap, extractor, args.label, args.max_sessions, args.seed
        )
        destination = "stdout"
    else:
        output = (output_arg or default_output_path(pcap)).expanduser()
        if output.exists() and not args.force:
            raise SystemExit(
                f"Output already exists: {output} (pass --force to overwrite)"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            session_count, packet_count = write_json(
                stream, pcap, extractor, args.label, args.max_sessions, args.seed
            )
        destination = str(output)

    print(
        f"Wrote {session_count} TLS sessions and {packet_count} TLS packets to {destination}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
