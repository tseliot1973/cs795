#!/usr/bin/env python3
"""Train a linear probe from labeled TLS-session JSON files.

For a mixed file, use the classifier's task and demonstration count::

    python3 probe_training.py --input mixed.tls_sessions.json --task c2 --few-shot 10

This mode probes the classifier prompt before the target answer. Demonstrations
are excluded from all probe targets. The split holds out individual sessions.

Each positional input has the form LABEL=PATH. Labels may be repeated so that
the default, leakage-resistant split can hold out entire captures::

    python3 probe_training.py \
        negative=negative-a.tls_sessions.json \
        negative=negative-b.tls_sessions.json \
        positive=positive-a.tls_sessions.json \
        positive=positive-b.tls_sessions.json

The JSON files are streamed one session at a time. A frozen Hugging Face model
encodes a compact textual representation of every session, and only a linear
classifier is trained on the resulting activations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from random_mix import index_sessions
from session_prompts import TASK_INSTRUCTIONS, classification_context, encode_queries, read_session, session_to_text
from session_labels import LABELS, session_label


EXPECTED_FORMAT = "tls-session-packets-v1"


@dataclass(frozen=True)
class InputFile:
    label: str | None
    path: Path


@dataclass
class MixedSessions:
    data: mmap.mmap
    spans: list[tuple[int, int]]
    task: str
    messages: list[dict[str, str]]
    held_out: set[int]
    indices: list[int]
    labels: list[int]

    @classmethod
    def from_input(cls, data: mmap.mmap, args: argparse.Namespace) -> MixedSessions:
        spans = index_sessions(data)
        messages, held_out = classification_context(
            data, spans, args.task, args.few_shot, args.max_packets
        )
        eligible = (i for i in range(len(spans)) if i not in held_out)
        indices = list(islice(eligible, args.max_sessions_per_file or None))
        labels = [LABELS.index(read_session(data, spans, i, args.task)["label"]) for i in indices]
        if len(set(labels)) < 2:
            raise ValueError("The eligible probe targets must include both positive and negative sessions")
        return cls(data, spans, args.task, messages, held_out, indices, labels)

    def sessions(self) -> Iterator[dict[str, Any]]:
        for i in self.indices:
            yield read_session(self.data, self.spans, i, self.task)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def fraction(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed < 1.0:
        raise argparse.ArgumentTypeError("must be at least 0 and less than 1")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a frozen-model linear probe from labeled TLS-session JSON "
            "files produced by ingest_pcap.py."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        metavar="LABEL=JSON",
        help=(
            "positive=PATH or negative=PATH, one label per file; "
            "repeat labels for multiple captures"
        ),
    )
    parser.add_argument("--input", type=Path, help="mixed JSON with a label on each session (default: mixed.tls_sessions.json)")
    parser.add_argument("--task", choices=TASK_INSTRUCTIONS, help="classifier task for mixed input (default: tls-validity)")
    parser.add_argument("--few-shot", type=nonnegative_int, default=0, metavar="N",
                        help="use the classifier's first N/2 examples per class as demonstrations and exclude them from probe targets")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/Qwen3-8B"),
        help="local Hugging Face model directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("probe_output"),
        help="directory for the trained probe, metadata, and activation cache",
    )
    parser.add_argument(
        "--layer",
        type=positive_int,
        default=18,
        help=(
            "hidden-state layer to probe (1 means output of transformer block "
            "0)"
        ),
    )
    parser.add_argument(
        "--pooling",
        choices=("last", "mean"),
        default="last",
        help="turn token-level activations into one vector per session",
    )
    parser.add_argument(
        "--max-packets",
        type=positive_int,
        help="maximum packets represented from each session (mixed: 32, labeled captures: 64)",
    )
    parser.add_argument(
        "--max-tokens",
        type=positive_int,
        help="mixed: reject prompts above this limit (default: model context); labeled captures: truncate (default: 1024)",
    )
    parser.add_argument(
        "--max-sessions-per-file",
        type=nonnegative_int,
        default=0,
        help="limit sessions from each JSON input; 0 uses every session",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=2,
        help="encoder batch size",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="device used by the frozen encoder",
    )
    parser.add_argument(
        "--activation-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="on-disk activation precision",
    )
    parser.add_argument(
        "--split-by",
        choices=("capture", "session"),
        help="hold out complete captures (default for labeled files) or sessions (default for mixed input)",
    )
    parser.add_argument(
        "--test-size",
        type=fraction,
        default=0.2,
        help="fraction reserved for evaluation; 0 trains on all sessions",
    )
    parser.add_argument(
        "--epochs",
        type=positive_int,
        default=5,
        help="passes over the cached training activations",
    )
    parser.add_argument(
        "--classifier-batch-size",
        type=positive_int,
        default=2048,
        help="batch size for fitting the scalable linear classifier",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed used for splitting and classifier training",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing probe.joblib and dataset arrays",
    )
    args = parser.parse_args(argv)
    if args.inputs:
        if args.input is not None or args.task or args.few_shot:
            parser.error("use --input, --task and --few-shot with a mixed dataset, separately from LABEL=JSON inputs")
        args.max_packets = args.max_packets or 64
        args.max_tokens = args.max_tokens or 1024
        args.split_by = args.split_by or "capture"
    else:
        args.input = args.input or Path("mixed.tls_sessions.json")
        args.task = args.task or "tls-validity"
        args.max_packets = args.max_packets or 32
        args.split_by = args.split_by or "session"
        if args.split_by == "capture" and args.test_size:
            parser.error("a single mixed file has no capture groups; use --split-by session")
    return args


def parse_inputs(values: Sequence[str]) -> list[InputFile]:
    result: list[InputFile] = []
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"Invalid input {value!r}; expected LABEL=PATH, for example "
                "negative=capture.tls_sessions.json"
            )
        label, raw_path = value.split("=", 1)
        label = session_label(label.strip())
        if not raw_path:
            raise ValueError(f"Invalid input {value!r}: path is empty")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Input JSON does not exist or is not a file: {path}")
        result.append(InputFile(label=label, path=path))

    if len({item.label for item in result}) < 2:
        raise ValueError("Supply at least one positive and one negative input")
    if len({item.path for item in result}) != len(result):
        raise ValueError("The same JSON path was supplied more than once")
    return result


def iter_sessions(path: Path) -> Iterator[dict[str, Any]]:
    """Stream sessions from the exact JSON format written by ingest_pcap.py."""
    in_sessions = False
    session_lines: list[str] = []

    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not in_sessions:
                # Early ingest exports omitted the optional format field.
                if stripped.startswith('"format"'):
                    try:
                        value = json.loads("{" + stripped.rstrip(",") + "}")
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{path}:{line_number}: invalid format field"
                        ) from exc
                    if value.get("format") != EXPECTED_FORMAT:
                        raise ValueError(
                            f"{path}: expected format {EXPECTED_FORMAT!r}, got "
                            f"{value.get('format')!r}"
                        )
                if stripped == '"sessions": [':
                    in_sessions = True
                continue

            if not session_lines:
                if line.startswith("  ]"):
                    break
                if line.startswith("    {"):
                    session_lines.append(line)
                elif stripped:
                    raise ValueError(
                        f"{path}:{line_number}: unexpected content in sessions array"
                    )
                continue

            session_lines.append(line)
            if line.startswith("    }"):
                raw_session = "".join(session_lines).rstrip()
                if raw_session.endswith(","):
                    raw_session = raw_session[:-1]
                try:
                    session = json.loads(raw_session)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid session JSON: {exc}"
                    ) from exc
                if not isinstance(session, dict) or not isinstance(
                    session.get("packets"), list
                ):
                    raise ValueError(
                        f"{path}:{line_number}: session has no packets array"
                    )
                yield session
                session_lines.clear()

    if not in_sessions:
        raise ValueError(f"{path}: missing sessions array")
    if session_lines:
        raise ValueError(f"{path}: incomplete final session")


def limited_sessions(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    for index, session in enumerate(iter_sessions(path)):
        if limit and index >= limit:
            return
        yield session


def count_sessions(path: Path, limit: int) -> int:
    return sum(1 for _ in limited_sessions(path, limit))


def batched(values: Iterable[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def require_dependencies() -> dict[str, Any]:
    try:
        import joblib
        import numpy as np
        import torch
        from sklearn.linear_model import SGDClassifier
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            classification_report,
            confusion_matrix,
            roc_auc_score,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependencies. Install them in this environment with:\n"
            "  python3 -m pip install torch transformers scikit-learn joblib numpy "
            "safetensors\n"
            f"Original import error: {exc}"
        ) from exc
    return locals()


def select_device(torch: Any, requested: str) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("--device cuda requested, but CUDA is unavailable")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise ValueError("--device mps requested, but MPS is unavailable")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_layers(model: Any) -> Any:
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError(
        "Could not locate transformer layers on the selected model architecture"
    )


def activation_spec(item: InputFile, args: argparse.Namespace) -> dict[str, Any]:
    stat = item.path.stat()
    return {
        "source": str(item.path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "model": str(args.model.expanduser().resolve()),
        "layer": args.layer,
        "pooling": args.pooling,
        "max_packets": args.max_packets,
        "max_tokens": args.max_tokens,
        "max_sessions": args.max_sessions_per_file,
        "activation_dtype": args.activation_dtype,
    }


def cache_paths(
    item: InputFile, args: argparse.Namespace, mixed: MixedSessions | None = None
) -> tuple[Path, Path, dict[str, Any]]:
    spec = activation_spec(item, args)
    if mixed is not None:
        spec.update({
            "prompt_format_version": 1,
            "task": mixed.task,
            "input_sha256": hashlib.sha256(mixed.data).hexdigest(),
            "prefix_sha256": hashlib.sha256(json.dumps(mixed.messages).encode()).hexdigest(),
            "few_shot_input_indices": [i + 1 for i in sorted(mixed.held_out)],
        })
    digest = hashlib.sha256(
        json.dumps(spec, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    stem = "".join(character if character.isalnum() else "_" for character in item.path.stem)
    base = args.output_dir / "activation_cache" / f"{stem}-{digest}"
    return base.with_suffix(".npy"), base.with_suffix(".json"), spec


def valid_cache(array_path: Path, metadata_path: Path, spec: dict[str, Any]) -> bool:
    if not array_path.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("spec") == spec and metadata.get("complete") is True


def extract_activations(
    item: InputFile,
    array_path: Path,
    metadata_path: Path,
    spec: dict[str, Any],
    args: argparse.Namespace,
    modules: dict[str, Any],
    model: Any,
    tokenizer: Any,
    device: str,
    mixed: MixedSessions | None = None,
) -> None:
    np = modules["np"]
    torch = modules["torch"]
    session_count = len(mixed.indices) if mixed else count_sessions(item.path, args.max_sessions_per_file)
    if session_count == 0:
        raise ValueError(f"Input contains no sessions: {item.path}")

    hidden_size = int(model.config.hidden_size)
    dtype = np.float16 if args.activation_dtype == "float16" else np.float32
    temporary_path = array_path.with_name(array_path.name + ".incomplete")
    output = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=dtype,
        shape=(session_count, hidden_size),
    )

    layers = model_layers(model)
    if args.layer > len(layers):
        raise ValueError(
            f"--layer {args.layer} exceeds the model's {len(layers)} layers"
        )

    captured: dict[str, Any] = {}

    def capture_layer(_module: Any, _inputs: Any, output_value: Any) -> None:
        captured["hidden"] = (
            output_value[0] if isinstance(output_value, tuple) else output_value
        )

    handle = layers[args.layer - 1].register_forward_hook(capture_layer)
    written = 0
    try:
        session_iter = mixed.sessions() if mixed else limited_sessions(item.path, args.max_sessions_per_file)
        for session_batch in batched(session_iter, args.batch_size):
            if mixed:
                context = model.config.max_position_embeddings
                tokens = encode_queries(tokenizer, mixed.messages, session_batch, args.max_packets,
                                        min(context, args.max_tokens or context))
            else:
                texts = [session_to_text(session, args.max_packets) for session in session_batch]
                tokens = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                   max_length=args.max_tokens)
            tokens = {name: tensor.to(device) for name, tensor in tokens.items()}
            captured.clear()
            with torch.inference_mode():
                model(**tokens, use_cache=False)
            hidden = captured.get("hidden")
            if hidden is None:
                raise RuntimeError("The transformer layer hook captured no activation")

            mask = tokens["attention_mask"]
            if args.pooling == "last":
                # Locate the final real token for either left- or right-padded
                # tokenizers.
                token_indices = (
                    mask.shape[1] - 1 - mask.flip(dims=(1,)).argmax(dim=1)
                )
                row_indices = torch.arange(hidden.shape[0], device=hidden.device)
                pooled = hidden[row_indices, token_indices]
            else:
                expanded_mask = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * expanded_mask).sum(dim=1) / expanded_mask.sum(
                    dim=1
                ).clamp_min(1)

            values = pooled.float().cpu().numpy().astype(dtype, copy=False)
            output[written : written + len(values)] = values
            written += len(values)
            print(
                f"[{item.label or 'mixed'}] {item.path.name}: encoded "
                f"{written}/{session_count} sessions",
                file=sys.stderr,
            )
    finally:
        handle.remove()

    if written != session_count:
        raise RuntimeError(
            f"Session count changed while reading {item.path}: "
            f"expected {session_count}, encoded {written}"
        )
    output.flush()
    del output
    temporary_path.replace(array_path)
    metadata_path.write_text(
        json.dumps(
            {
                "complete": True,
                "spec": spec,
                "sessions": session_count,
                "hidden_size": hidden_size,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def capture_split(
    inputs: Sequence[InputFile], label_ids: Sequence[int], test_size: float, seed: int
) -> tuple[set[int], set[int]]:
    by_label: dict[int, list[int]] = defaultdict(list)
    for source_id, label_id in enumerate(label_ids):
        by_label[label_id].append(source_id)

    too_small = [label_id for label_id, ids in by_label.items() if len(ids) < 2]
    if too_small:
        labels = sorted({inputs[index].label for label_id in too_small for index in by_label[label_id]})
        raise ValueError(
            "Capture-level evaluation requires at least two JSON files for every "
            f"class; insufficient captures for: {', '.join(labels)}. Add captures, "
            "use --split-by session, or use --test-size 0 to train without a test set."
        )

    rng = random.Random(seed)
    train_sources: set[int] = set()
    test_sources: set[int] = set()
    for source_ids in by_label.values():
        rng.shuffle(source_ids)
        test_count = max(1, round(len(source_ids) * test_size))
        test_count = min(test_count, len(source_ids) - 1)
        test_sources.update(source_ids[:test_count])
        train_sources.update(source_ids[test_count:])
    return train_sources, test_sources


def chunk_indices(indices: Any, size: int) -> Iterator[Any]:
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.input is None:
            return train(args, parse_inputs(args.inputs))
        path = args.input.expanduser().resolve()
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            mixed = MixedSessions.from_input(data, args)
            return train(args, [InputFile(None, path)], mixed)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


def train(args: argparse.Namespace, inputs: list[InputFile], mixed: MixedSessions | None = None) -> int:
    args.model = args.model.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.model.is_dir():
        raise SystemExit(f"Model directory does not exist: {args.model}")

    probe_path = args.output_dir / "probe.joblib"
    dataset_path = args.output_dir / "activations.npy"
    labels_path = args.output_dir / "labels.npy"
    sources_path = args.output_dir / "source_ids.npy"
    metadata_path = args.output_dir / "training_metadata.json"
    replaceable = (probe_path, dataset_path, labels_path, sources_path, metadata_path)
    if not args.force and any(path.exists() for path in replaceable):
        raise SystemExit(
            f"Training output already exists in {args.output_dir}; pass --force "
            "to replace it (the per-file activation cache will be reused)."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "activation_cache").mkdir(parents=True, exist_ok=True)

    modules = require_dependencies()
    np = modules["np"]
    torch = modules["torch"]
    AutoModel = modules["AutoModel"]
    AutoTokenizer = modules["AutoTokenizer"]

    cache_records: list[tuple[Path, Path, dict[str, Any]]] = []
    missing_cache = False
    for item in inputs:
        array_path, cache_metadata_path, spec = cache_paths(item, args, mixed)
        cache_records.append((array_path, cache_metadata_path, spec))
        missing_cache |= not valid_cache(array_path, cache_metadata_path, spec)

    if missing_cache:
        device = select_device(torch, args.device)
        print(f"Loading frozen encoder {args.model} on {device}", file=sys.stderr)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if mixed:
            tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(
            args.model,
            torch_dtype="auto",
            local_files_only=True,
        ).to(device)
        model.eval()

        for item, (array_path, cache_metadata_path, spec) in zip(
            inputs, cache_records, strict=True
        ):
            if valid_cache(array_path, cache_metadata_path, spec):
                print(f"Reusing activation cache for {item.path.name}", file=sys.stderr)
                continue
            extract_activations(
                item,
                array_path,
                cache_metadata_path,
                spec,
                args,
                modules,
                model,
                tokenizer,
                device,
                mixed,
            )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    else:
        print("Reusing all per-file activation caches", file=sys.stderr)

    classes = list(LABELS)
    arrays = [np.load(record[0], mmap_mode="r") for record in cache_records]
    hidden_sizes = {array.shape[1] for array in arrays}
    if len(hidden_sizes) != 1:
        raise RuntimeError("Cached activation dimensions do not agree")
    total_sessions = sum(array.shape[0] for array in arrays)
    if mixed and total_sessions != len(mixed.indices):
        raise ValueError("Cached activation count differs from the number of eligible mixed sessions")
    hidden_size = hidden_sizes.pop()

    X = np.lib.format.open_memmap(
        dataset_path,
        mode="w+",
        dtype=np.dtype(args.activation_dtype),
        shape=(total_sessions, hidden_size),
    )
    y = np.lib.format.open_memmap(
        labels_path, mode="w+", dtype=np.int32, shape=(total_sessions,)
    )
    source_ids = np.lib.format.open_memmap(
        sources_path, mode="w+", dtype=np.int32, shape=(total_sessions,)
    )
    offset = 0
    for source_id, (item, array) in enumerate(zip(inputs, arrays, strict=True)):
        end = offset + len(array)
        X[offset:end] = array
        y[offset:end] = mixed.labels if mixed else classes.index(item.label)
        source_ids[offset:end] = source_id
        offset = end
    X.flush()
    y.flush()
    source_ids.flush()

    all_indices = np.arange(total_sessions)
    if args.test_size == 0:
        train_indices = all_indices
        test_indices = np.empty(0, dtype=np.int64)
        train_sources = set(range(len(inputs)))
        test_sources: set[int] = set()
    elif args.split_by == "capture":
        try:
            train_sources, test_sources = capture_split(
                inputs, [classes.index(item.label) for item in inputs], args.test_size, args.seed
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        train_indices = np.flatnonzero(np.isin(source_ids, sorted(train_sources)))
        test_indices = np.flatnonzero(np.isin(source_ids, sorted(test_sources)))
    else:
        from sklearn.model_selection import train_test_split

        print(
            "Warning: session-level splitting can leak capture-specific patterns "
            "between train and test sets.",
            file=sys.stderr,
        )
        train_indices, test_indices = train_test_split(
            all_indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=np.asarray(y),
        )
        train_sources = set(range(len(inputs)))
        test_sources = set(range(len(inputs)))

    train_counts = Counter(int(value) for value in np.asarray(y[train_indices]))
    missing_train_classes = set(range(len(classes))) - set(train_counts)
    if missing_train_classes:
        raise SystemExit(
            "Training split is missing classes: "
            + ", ".join(classes[index] for index in sorted(missing_train_classes))
        )

    StandardScaler = modules["StandardScaler"]
    SGDClassifier = modules["SGDClassifier"]
    Pipeline = modules["Pipeline"]
    scaler = StandardScaler()
    for indices in chunk_indices(train_indices, args.classifier_batch_size):
        scaler.partial_fit(np.asarray(X[indices], dtype=np.float32))

    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        random_state=args.seed,
        average=True,
    )
    class_ids = np.arange(len(classes), dtype=np.int32)
    class_weights = {
        class_id: len(train_indices) / (len(classes) * count)
        for class_id, count in train_counts.items()
    }
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        shuffled = train_indices.copy()
        rng.shuffle(shuffled)
        for indices in chunk_indices(shuffled, args.classifier_batch_size):
            batch_y = np.asarray(y[indices])
            batch_x = scaler.transform(np.asarray(X[indices], dtype=np.float32))
            sample_weight = np.asarray(
                [class_weights[int(label)] for label in batch_y], dtype=np.float64
            )
            classifier.partial_fit(
                batch_x,
                batch_y,
                classes=class_ids,
                sample_weight=sample_weight,
            )
        print(f"Trained probe epoch {epoch + 1}/{args.epochs}", file=sys.stderr)

    pipeline = Pipeline((("scaler", scaler), ("classifier", classifier)))
    metrics: dict[str, Any] = {}
    if len(test_indices):
        predictions: list[Any] = []
        probabilities: list[Any] = []
        for indices in chunk_indices(test_indices, args.classifier_batch_size):
            batch_x = np.asarray(X[indices], dtype=np.float32)
            predictions.append(pipeline.predict(batch_x))
            probabilities.append(pipeline.predict_proba(batch_x))
        predicted = np.concatenate(predictions)
        probability = np.concatenate(probabilities)
        actual = np.asarray(y[test_indices])
        metrics = {
            "accuracy": float(modules["accuracy_score"](actual, predicted)),
            "classification_report": modules["classification_report"](
                actual,
                predicted,
                labels=class_ids,
                target_names=classes,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": modules["confusion_matrix"](
                actual, predicted, labels=class_ids
            ).tolist(),
        }
        metrics["roc_auc"] = float(modules["roc_auc_score"](actual, probability[:, 1]))
        metrics["average_precision"] = float(
            modules["average_precision_score"](actual, probability[:, 1])
        )

    artifact = {
        "pipeline": pipeline,
        "classes": classes,
        "model": str(args.model),
        "layer": args.layer,
        "pooling": args.pooling,
        "max_packets": args.max_packets,
        "max_tokens": args.max_tokens,
    }
    if mixed:
        artifact.update(task=mixed.task, messages=mixed.messages, prompt_format_version=1)
    modules["joblib"].dump(artifact, probe_path)

    metadata = {
        "classes": classes,
        "inputs": [
            {
                "label": item.label,
                "path": str(item.path),
                "sessions": int(arrays[index].shape[0]),
                "split": (
                    "test"
                    if index in test_sources and index not in train_sources
                    else "train"
                    if index in train_sources and index not in test_sources
                    else "mixed"
                ),
            }
            for index, item in enumerate(inputs)
        ],
        "encoder": {
            "model": str(args.model),
            "layer": args.layer,
            "pooling": args.pooling,
            "max_packets": args.max_packets,
            "max_tokens": args.max_tokens,
            "activation_dtype": args.activation_dtype,
        },
        "training": {
            "split_by": args.split_by,
            "test_size": args.test_size,
            "seed": args.seed,
            "epochs": args.epochs,
            "train_sessions": int(len(train_indices)),
            "test_sessions": int(len(test_indices)),
        },
        "metrics": metrics,
    }
    if mixed:
        metadata.update({
            "task": mixed.task,
            "input_sha256": cache_records[0][2]["input_sha256"],
            "few_shot": args.few_shot,
            "few_shot_input_indices": [i + 1 for i in sorted(mixed.held_out)],
            "train_input_indices": [mixed.indices[i] + 1 for i in train_indices],
            "test_input_indices": [mixed.indices[i] + 1 for i in test_indices],
        })
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"Saved trained probe to {probe_path}")
    print(f"Saved training metadata to {metadata_path}")
    if metrics:
        print(f"Test accuracy: {metrics['accuracy']:.4f}")
        if "roc_auc" in metrics:
            print(f"Test ROC AUC: {metrics['roc_auc']:.4f}")
            print(f"Test average precision: {metrics['average_precision']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
