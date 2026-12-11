#!/usr/bin/env python3
"""Classify TLS sessions with local Qwen3-8B and save resumable SQLite results.

    python classify_sessions.py --limit 10
    python classify_sessions.py --few-shot 10 -o balanced-ten-shot.sqlite3
    python classify_sessions.py                  # continue the same evaluation
    python classify_sessions.py --task c2 --input c2-mix.json -o c2.sqlite3
    python classify_sessions.py --stats-only     # no model or input file needed

The predictions table uses the 1-based position in the mixed file as its key.
The metrics view covers committed predictions. Rates are fractions, with NULL
for a zero denominator. The positive logit margin is the positive score minus
the negative score. Invalid TLS ordering is positive for tls-validity, and
command-and-control traffic is positive for c2.
"""

import argparse
from contextlib import closing
import hashlib
from itertools import islice
import json
import mmap
from pathlib import Path
import sqlite3
import sys
import time

from probe_training import batched, nonnegative_int, positive_int, select_device
from random_mix import index_sessions
from session_prompts import (
    PACKET_INSTRUCTIONS, TASK_INSTRUCTIONS, classification_context, encode_queries, read_session,
)


METRICS_VIEW = """
CREATE VIEW IF NOT EXISTS metrics AS
WITH counts AS (
    SELECT count(*) AS evaluated,
           count(CASE WHEN truth = 'positive' AND prediction = 'positive' THEN 1 END) AS TP,
           count(CASE WHEN truth = 'negative' AND prediction = 'negative' THEN 1 END) AS TN,
           count(CASE WHEN truth = 'negative' AND prediction = 'positive' THEN 1 END) AS FP,
           count(CASE WHEN truth = 'positive' AND prediction = 'negative' THEN 1 END) AS FN
    FROM predictions
)
SELECT *, 1.0 * (TP + TN) / evaluated AS accuracy, 1.0 * TP / (TP + FN) AS TPR,
          1.0 * FP / (FP + TN) AS FPR, 1.0 * TP / (TP + FP) AS precision
FROM counts
"""


def prepare_database(db, settings, total):
    # Commit the schema and run identity together. A resumed run must refer to
    # the same ordered input and classifier before it can append predictions.
    db.execute("BEGIN IMMEDIATE")
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS run (
            id INTEGER PRIMARY KEY CHECK (id = 1), settings TEXT, total_sessions INTEGER
        )""")
        record = (json.dumps(settings, sort_keys=True), total)
        db.execute("INSERT OR IGNORE INTO run VALUES (1, ?, ?)", record)
        saved = tuple(db.execute("SELECT settings, total_sessions FROM run").fetchone())
        # The original TLS classifier used the same prompt and B-minus-A margin.
        # Only its stored label names and the task field need upgrading.
        old_settings = {key: value for key, value in settings.items() if key != "task"}
        upgrade = (settings["task"] == "tls-validity"
                   and saved == (json.dumps(old_settings, sort_keys=True), total))
        if saved != record and not upgrade:
            raise ValueError("Input or classifier settings changed. Choose a new --output.")
        if upgrade:
            db.execute("DROP VIEW metrics")
            db.execute("ALTER TABLE predictions RENAME TO legacy_predictions")
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            input_index INTEGER PRIMARY KEY, session_id INTEGER NOT NULL,
            truth TEXT NOT NULL CHECK (truth IN ('negative', 'positive')),
            prediction TEXT NOT NULL CHECK (prediction IN ('negative', 'positive')),
            positive_logit_margin REAL NOT NULL
        )""")
        if upgrade:
            db.execute("""INSERT INTO predictions
                SELECT input_index, session_id,
                       CASE truth WHEN 'invalid' THEN 'positive' WHEN 'valid' THEN 'negative' END,
                       CASE prediction WHEN 'invalid' THEN 'positive' WHEN 'valid' THEN 'negative' END,
                       invalid_logit_margin
                FROM legacy_predictions""")
            db.execute("DROP TABLE legacy_predictions")
            db.execute("UPDATE run SET settings = ? WHERE id = 1", (record[0],))
        db.execute(METRICS_VIEW)


def print_metrics(db):
    row = db.execute("SELECT total_sessions, metrics.* FROM run CROSS JOIN metrics").fetchone()
    print(json.dumps(dict(row), indent=2))


class QwenClassifier:
    def __init__(self, model_path, device, messages):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ValueError("Install torch and transformers>=4.51 in this environment.") from exc

        self.messages = messages
        self.torch = torch
        self.device = select_device(torch, device)
        print(f"Loading {model_path} on {self.device}", file=sys.stderr)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.answer_ids = []
        for answer in ("A", "B"):
            ids = self.tokenizer.encode(answer, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected a single Qwen token for {answer!r}")
            self.answer_ids.append(ids[0])
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype="auto"
        ).to(self.device).eval()

    def predict(self, sessions, max_packets):
        inputs = encode_queries(
            self.tokenizer, self.messages, sessions, max_packets, self.model.config.max_position_embeddings
        )
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits
            scores = logits[:, -1, self.answer_ids].float()
            margins = scores[:, 1] - scores[:, 0]
            if not self.torch.isfinite(margins).all().item():
                raise ValueError("Model returned a non-finite class score")
            return margins.tolist()


def evaluate(args, db):
    model = args.model.resolve(strict=True)
    with args.input.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        spans = index_sessions(data)
        settings = {
            "input_sha256": hashlib.sha256(data).hexdigest(),
            "model": str(model),
            "model_files": {
                p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                for p in sorted(model.iterdir())
                if p.is_file() and p.suffix in (".safetensors", ".json", ".txt", ".jinja")
            },
            "task": args.task,
            "prompt": TASK_INSTRUCTIONS[args.task] + PACKET_INSTRUCTIONS,
            "feature_format_version": 1,
            "max_packets": args.max_packets,
        }
        total = len(spans) - args.few_shot
        messages, held_out = classification_context(data, spans, args.task, args.few_shot, args.max_packets)
        if args.few_shot:
            settings["few_shot"] = args.few_shot
            settings["few_shot_input_indices"] = [i + 1 for i in sorted(held_out)]
        prepare_database(db, settings, total)
        # The last one-based input index is the next zero-based offset.
        start, completed = db.execute("SELECT coalesce(max(input_index), 0), count(*) FROM predictions").fetchone()
        if completed == total:
            return
        pending = (i for i in range(start, len(spans)) if i not in held_out)
        if args.limit is not None:
            pending = islice(pending, min(args.limit, total - completed))
        classifier = QwenClassifier(model, args.device, messages)
        last_report = None
        for indices in batched(pending, args.batch_size):
            sessions = [read_session(data, spans, i, args.task) for i in indices]
            margins = classifier.predict(sessions, args.max_packets)
            with db:
                for i, session, margin in zip(indices, sessions, margins, strict=True):
                    prediction = "positive" if margin > 0 else "negative"
                    db.execute("""INSERT INTO predictions VALUES (?, ?, ?, ?, ?)
                                  ON CONFLICT(input_index) DO NOTHING""",
                               (i + 1, session["session_id"], session["label"], prediction, margin))
            completed += len(indices)
            now = time.monotonic()
            if last_report is None or now - last_report >= 30:
                print(f"Classified {completed}/{total}", file=sys.stderr)
                last_report = now


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASK_INSTRUCTIONS, default="tls-validity",
                        help="positive class: invalid TLS ordering (tls-validity) or C2 traffic (c2)")
    parser.add_argument("--input", type=Path, default=Path("mixed.tls_sessions.json"))
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-8B"))
    parser.add_argument("-o", "--output", type=Path, default=Path("mixed.classifications.sqlite3"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--few-shot", type=nonnegative_int, default=0, metavar="N",
                        help="hold out the first N/2 positive and N/2 negative sessions as labelled "
                             "examples in every prompt. N must be even (default: 0)")
    parser.add_argument("--max-packets", type=positive_int, default=32,
                        help="maximum leading packets per session in the prompt (default: 32)")
    parser.add_argument("--limit", type=positive_int, help="maximum additional sessions this run")
    parser.add_argument("--stats-only", action="store_true", help="show metrics from an existing output")
    args = parser.parse_args()
    try:
        if args.stats_only:
            connection = sqlite3.connect(args.output.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            if not args.input.is_file() or not args.model.is_dir():
                raise ValueError("Expected an input JSON file and a local model directory")
            connection = sqlite3.connect(args.output)
        with closing(connection) as db:
            db.row_factory = sqlite3.Row
            if not args.stats_only:
                evaluate(args, db)
            print_metrics(db)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Rerun the same command to resume from the last committed batch.\n")
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
