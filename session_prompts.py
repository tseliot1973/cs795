"""Classifier prompts and demonstration selection shared with mixed-input probes."""

import json
from typing import Any

from session_labels import LABELS, session_label


TASK_INSTRUCTIONS = {
    "tls-validity": (
        "Determine whether this session follows valid TLS record ordering. "
        "Answer A for a valid TLS session or B for an invalid TLS session. "
    ),
    "c2": (
        "Determine whether this TLS session carries command-and-control (C2) traffic. "
        "Answer A for non-C2 traffic or B for C2 traffic. "
    ),
}
# PACKET_INSTRUCTIONS = (
#     "Use the timing, sizes, direction between client and server, and TLS record types as evidence. "
#     "The packet trace starts at the beginning of the session and may be capped. "
#     "Return only the letter."
# )
PACKET_INSTRUCTIONS = (
    "The packet trace starts at the beginning of the session and may be capped. "
    "Return only the letter."
)


def session_to_text(session: dict[str, Any], max_packets: int) -> str:
    rows = ["TLS traffic session"]
    previous_time = 0.0
    for packet in session["packets"][:max_packets]:
        direction = (
            "C>S"
            if packet.get("direction") == "client_to_server"
            else "S>C"
        )
        relative_time = float(packet.get("relative_time", previous_time))
        delta = max(0.0, relative_time - previous_time)
        previous_time = relative_time
        content_types = packet.get("tls_record_content_types", [])
        type_names = ",".join(
            str(entry.get("name", "unknown"))
            for entry in content_types
            if isinstance(entry, dict)
        ) or "unknown"
        rows.append(
            f"{direction} size={int(packet.get('packet_size', 0))} "
            f"delta={delta:.6f} type={type_names}"
        )
    return "\n".join(rows)


def read_session(data, spans, index, task):
    start, end = spans[index]
    session = json.loads(data[start:end])
    try:
        session["label"] = session_label(session.get("label"), legacy_tls=task == "tls-validity")
    except ValueError as exc:
        raise ValueError(f"Session at input index {index + 1}: {exc}") from exc
    return session


def balanced_examples(data, spans, task, count):
    """Yield the first count/2 sessions of each class in input order."""
    if count == 0:
        return
    if count % 2:
        raise ValueError("--few-shot must be even for equal positive and negative example counts")
    if count >= len(spans):
        raise ValueError(f"--few-shot must leave at least one of the {len(spans)} sessions to classify")
    per_class = count // 2
    remaining = dict.fromkeys(LABELS, per_class)
    for index in range(len(spans)):
        session = read_session(data, spans, index, task)
        label = session["label"]
        if remaining[label]:
            remaining[label] -= 1
            yield index, session
            if not any(remaining.values()):
                return
    missing = ", ".join(f"{n} more {label}" for label, n in remaining.items() if n)
    raise ValueError(f"--few-shot {count} requires {per_class} sessions of each class. Need {missing}")


def traffic_message(session, max_packets):
    traffic = (
        f"Duration (seconds): {session['duration']:.6f}\n"
        f"TLS packets in full session: {len(session['packets'])}\n"
        + session_to_text(session, max_packets)
    )
    return {"role": "user", "content": traffic}


def classification_context(data, spans, task, few_shot, max_packets):
    """Build the classifier prefix and return its zero-based demonstration indices."""
    messages = [{"role": "system", "content": TASK_INSTRUCTIONS[task] + PACKET_INSTRUCTIONS}]
    held_out = set()
    for index, example in balanced_examples(data, spans, task, few_shot):
        held_out.add(index)
        messages.append(traffic_message(example, max_packets))
        answer = "A" if example["label"] == "negative" else "B"
        messages.append({"role": "assistant", "content": answer})
    return messages, held_out


def encode_queries(tokenizer, messages, sessions, max_packets, max_tokens):
    prompts = []
    for session in sessions:
        prompts.append(tokenizer.apply_chat_template(
            [*messages, traffic_message(session, max_packets)],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ))
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    if inputs.input_ids.shape[1] > max_tokens:
        raise ValueError("Prompt exceeds token limit. Reduce --few-shot or --max-packets and use a new output.")
    return inputs
