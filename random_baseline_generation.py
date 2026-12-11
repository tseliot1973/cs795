#!/usr/bin/env python3
"""Generate synthetic TLS 1.3 packet traces with an invalid record order.

    python random_baseline_generation.py 100 --seed 42 -o baseline.json

Each packet represents one outer TLS record. The tls_version field identifies
the protocol being modeled. Sizes and interarrival times are synthetic, and
each trace starts at the beginning of the connection.
"""

import argparse
import json
from pathlib import Path
import random
import sys

from session_labels import LABELS


CLIENT = "client_to_server"
SERVER = "server_to_client"
CCS, HANDSHAKE, PROTECTED = 20, 22, 23
# Content type name and synthetic packet size range (including the TLS header).
RECORD_TYPES = {
    CCS: ("change_cipher_spec", 6, 6),
    HANDSHAKE: ("handshake", 128, 1460),
    PROTECTED: ("application_data", 32, 1460),
}


def shuffled_records(rng):
    # Start from a 1-RTT handshake. Both encrypted handshake flights and
    # subsequent encrypted traffic use outer type 23 (RFC 8446 section 5.2).
    client_hello = (CLIENT, HANDSHAKE)
    server_hello = (SERVER, HANDSHAKE)
    records = [client_hello, server_hello]
    violation = rng.choice(("reversed_hellos", "early_ccs", "early_server_ciphertext"))
    compatibility_mode = violation == "early_ccs" or rng.choice((True, False))
    if compatibility_mode:
        records.append((SERVER, CCS))
    records.append((SERVER, PROTECTED))
    if compatibility_mode:
        records.append((CLIENT, CCS))
    records.append((CLIENT, PROTECTED))

    traffic = [(peer, PROTECTED) for peer in (CLIENT, SERVER)
               for _ in range(rng.randint(1, 24))]
    rng.shuffle(traffic)
    records.extend(traffic)

    # Move one record across a required ordering boundary. Only the client
    # can send 0-RTT data, so the server ciphertext case is unambiguous.
    if violation == "reversed_hellos":
        records[0], records[1] = records[1], records[0]
    elif violation == "early_ccs":
        records.remove((CLIENT, CCS))
        records.insert(0, (CLIENT, CCS))
    else:
        records.remove((SERVER, PROTECTED))
        records.insert(1, (SERVER, PROTECTED))
    return records


def generate_session(session_id, rng, label="positive"):
    start = rng.uniform(1_700_000_000, 1_710_000_000)
    timestamp = start
    packets = []
    for index, (direction, value) in enumerate(shuffled_records(rng), start=1):
        name, min_size, max_size = RECORD_TYPES[value]
        timestamp += rng.randint(1, 100_000) / 1_000_000
        packets.append({
            "timestamp": timestamp,
            "relative_time": timestamp - start,
            "direction": direction,
            "tls_record_content_types": [{"value": value, "name": name}],
            "packet_size": rng.randint(min_size, max_size),
            "packet_index": index,
        })

    return {
        "session_id": session_id,
        "label": label,
        "tls_version": "1.3",
        "client": {"ip": f"192.0.2.{rng.randint(1, 254)}", "port": rng.randint(49152, 65535)},
        "server": {"ip": f"198.51.100.{rng.randint(1, 254)}", "port": 443},
        "start_time": start,
        "end_time": timestamp,
        "duration": timestamp - start,
        "ended_with_fin": True,
        "ended_with_rst": False,
        "tcp_payload_packet_count": len(packets),
        "tls_packet_count": len(packets),
        "packets": packets,
    }


def write_baseline(stream, count, rng, label="positive"):
    stream.write('{\n  "format": "tls-session-packets-v1",\n  "sessions": [\n')
    total_packets = 0
    for session_id in range(1, count + 1):
        session = generate_session(session_id, rng, label)
        packets = session.pop("packets")
        total_packets += len(packets)
        if session_id > 1:
            stream.write(",\n")
        stream.write("    {\n")
        for key, value in session.items():
            stream.write(f"      {json.dumps(key)}: {json.dumps(value)},\n")
        stream.write('      "packets": [\n')
        stream.write(",\n".join("        " + json.dumps(packet, separators=(",", ":"))
                                for packet in packets))
        stream.write("\n      ]\n    }")
    stats = {"sessions_yielded": count, "packets_processed": total_packets}
    stream.write('\n  ],\n  "extractor_stats": ' + json.dumps(stats) + '\n}\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("count", type=int, help="number of invalid sessions to generate")
    parser.add_argument("--label", choices=LABELS, default="positive",
                        help="class for the generated traces (default: %(default)s)")
    parser.add_argument("--seed", type=int, help="reproduce a random baseline")
    parser.add_argument("-o", "--output", type=Path, default=Path("random_baseline.tls_sessions.json"),
                        help="output file (default: %(default)s), or - for stdout")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args()
    if args.count < 0:
        parser.error("count must be zero or greater")

    rng = random.Random(args.seed)
    if args.output == Path("-"):
        write_baseline(sys.stdout, args.count, rng, args.label)
    else:
        output = args.output.expanduser()
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w" if args.force else "x", encoding="utf-8") as stream:
                write_baseline(stream, args.count, rng, args.label)
        except FileExistsError:
            parser.exit(1, f"Output already exists: {output} (pass --force to overwrite)\n")
        except OSError as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
