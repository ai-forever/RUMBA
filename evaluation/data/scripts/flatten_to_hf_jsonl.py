from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

def load_data(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def conversation_to_payload(item, idx):
    # Match ingestion user IDs without importing service clients or credentials.
    conv = item["conversation"]
    a, b = conv["speaker_a"], conv["speaker_b"]
    user = a if "user" in a.lower() else b
    return f"{user}_{idx}", None, item.get("sample_id", str(idx))


def normalize_role(role: str) -> str:
    role = (role or "").strip().lower()
    if role in {"user", "assistant", "system"}:
        return role
    return role


def extract_session_idx(key: str) -> int | None:
    m = re.fullmatch(r"session_(\d+)", key)
    if not m:
        return None
    return int(m.group(1))


def convert_conversation(raw_conversation: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(raw_conversation, dict):
        return []

    session_indices: list[int] = []
    for key in raw_conversation.keys():
        idx = extract_session_idx(key)
        if idx is not None:
            session_indices.append(idx)

    session_indices = sorted(set(session_indices))
    result: list[dict[str, Any]] = []

    for idx in session_indices:
        session_key = f"session_{idx}"
        session_dt_key = f"session_{idx}_date_time"

        raw_session = raw_conversation.get(session_key, [])
        session_datetime = raw_conversation.get(session_dt_key)

        if not isinstance(raw_session, list):
            raw_session = []

        converted_messages: list[dict[str, str]] = []
        for msg in raw_session:
            if not isinstance(msg, dict):
                continue

            role = normalize_role(str(msg.get("speaker", "")))
            text = msg.get("text", "")
            if text is None:
                text = ""

            converted_messages.append(
                {
                    "role": role,
                    "message": str(text),
                }
            )

        result.append(
            {
                "session_idx": idx,
                "session_datetime": session_datetime,
                "conversation": converted_messages,
            }
        )

    return result


def convert_evidence(raw_evidence: Any) -> list[int]:
    if not isinstance(raw_evidence, list):
        return []

    result: list[int] = []

    for item in raw_evidence:
        if isinstance(item, int):
            result.append(item)
            continue

        if item is None:
            continue

        s = str(item).strip()
        m = re.fullmatch(r"[Dd]?(\d+)", s)
        if m:
            result.append(int(m.group(1)))

    return result


def flatten_locomo_to_jsonl(in_path: str, out_path: str) -> None:
    data = load_data(in_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(data):
            user_id, _, _ = conversation_to_payload(item, idx)

            raw_conversation = item.get("conversation", {})
            converted_conversation = convert_conversation(raw_conversation)

            qa_list = item.get("qa") or []
            for qi, qa in enumerate(qa_list):
                row = {
                    "id": f"{idx}|q{qi}",
                    "conversation_idx": idx,
                    "user_id": user_id,
                    "question": qa.get("question", ""),
                    "answer": qa.get("answer", ""),
                    "category": qa.get("category", ""),
                    "subcategory": qa.get("subcategory", ""),
                    "subsubcategory": qa.get("subsubcategory", ""),
                    "text_temporal_expression": qa.get("text_temporal_expression", ""),
                    "evidence": convert_evidence(qa.get("evidence", [])),
                    "question_date": qa.get("question_date"),
                    "conversation": converted_conversation,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1

    print(f"[ok] wrote {n} QA rows -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    args = ap.parse_args()
    flatten_locomo_to_jsonl(args.inp, args.out)


if __name__ == "__main__":
    main()