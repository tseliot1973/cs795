#!/usr/bin/env python3
"""Shuffle whole sessions from two ingest_pcap.py JSON exports."""

import argparse
import codecs
import json
import mmap
import os
import random
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

from session_labels import session_label

WHITESPACE = re.compile(rb"[ \t\r\n]*")
DECODER = json.JSONDecoder()


def read_value(data, start):
    """Decode one JSON value and return the byte offset immediately after it."""
    size = 16384
    while True:
        end = min(start + size, len(data))
        # A window can end in the middle of a UTF-8 character.
        text, _ = codecs.utf_8_decode(data[start:end], "strict", end == len(data))
        try:
            value, length = DECODER.raw_decode(text)
        except json.JSONDecodeError:
            if end == len(data):
                raise
        else:
            stop = start + len(text[:length].encode("utf-8"))
            # A number can appear complete at the edge of a window.
            if stop == len(data) or data[stop:stop + 1] in b" \t\r\n,:]}":
                return value, stop
            if not isinstance(value, (int, float)) or end == len(data):
                raise ValueError(f"invalid JSON delimiter at byte {stop}")
        size *= 2


def consume(data, pos, token):
    if data[pos:pos + 1] != token:
        raise ValueError(f"expected {token.decode()!r} at byte {pos}")
    return WHITESPACE.match(data, pos + 1).end()


def index_array(data, pos):
    spans = []
    pos = consume(data, pos, b"[")
    if data[pos:pos + 1] != b"]":
        while True:
            session, stop = read_value(data, pos)
            if not isinstance(session, dict):
                raise ValueError(f"expected a session object at byte {pos}")
            spans.append((pos, stop))
            pos = WHITESPACE.match(data, stop).end()
            if data[pos:pos + 1] == b"]":
                break
            pos = consume(data, pos, b",")
    return spans, consume(data, pos, b"]")


def index_sessions(data):
    """Walk the top-level object, keeping only the byte ranges of sessions."""
    spans = None
    pos = consume(data, WHITESPACE.match(data).end(), b"{")
    while data[pos:pos + 1] != b"}":
        key, stop = read_value(data, pos)
        if not isinstance(key, str):
            raise ValueError("expected a top-level field name")
        pos = consume(data, WHITESPACE.match(data, stop).end(), b":")
        if key == "sessions":
            if spans is not None:
                raise ValueError("duplicate sessions array")
            spans, pos = index_array(data, pos)
        else:
            _, stop = read_value(data, pos)
            pos = WHITESPACE.match(data, stop).end()
        if data[pos:pos + 1] == b"}":
            break
        pos = consume(data, pos, b",")
        if data[pos:pos + 1] == b"}":
            raise ValueError(f"unexpected trailing comma at byte {pos}")
    if consume(data, pos, b"}") != len(data):
        raise ValueError("unexpected data after the top-level object")
    if spans is None:
        raise ValueError("missing sessions array")
    return spans


def labeled_session(data, start, stop):
    """Normalize the top-level label while preserving packet bytes and layout."""
    pos = consume(data, start, b"{")
    while data[pos:pos + 1] != b"}":
        key, end = read_value(data, pos)
        pos = consume(data, WHITESPACE.match(data, end).end(), b":")
        value, end = read_value(data, pos)
        if key == "label":
            label = session_label(value)
            if value == label:
                return data[start:stop]
            return data[start:pos] + json.dumps(label).encode() + data[end:stop]
        pos = WHITESPACE.match(data, end).end()
        if data[pos:pos + 1] != b"}":
            pos = consume(data, pos, b",")
    raise ValueError(f"missing session label at byte {start}")


def write_mix(path, entries):
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    with NamedTemporaryFile(dir=path.parent) as output:
        output.write(b'{\n  "format": "tls-session-packets-v1",\n  "sessions": [\n')
        for index, (data, start, stop) in enumerate(entries):
            if index:
                output.write(b",\n")
            output.write(b"    ")
            output.write(labeled_session(data, start, stop))
        output.write(b"\n  ]\n}\n")
        output.flush()
        # Publish only the completed mix, without overwriting an existing file.
        os.link(output.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs=2, type=Path, metavar="JSON",
                        help="exports with positive or negative session labels, in either order")
    parser.add_argument("-o", "--output", type=Path, default=Path("mixed.tls_sessions.json"),
                        help="new output file (default: mixed.tls_sessions.json)")
    parser.add_argument("--seed", type=int, help="repeat the same shuffle")
    args = parser.parse_args()

    with ExitStack() as stack:
        entries = []
        for path in args.inputs:
            try:
                source = stack.enter_context(path.open("rb"))
                data = stack.enter_context(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ))
                entries.extend((data, start, stop) for start, stop in index_sessions(data))
            except (OSError, ValueError) as exc:
                parser.exit(1, f"{path}: {exc}\n")

        random.Random(args.seed).shuffle(entries)
        try:
            write_mix(args.output, entries)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
    print(f"Wrote {len(entries)} sessions to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
