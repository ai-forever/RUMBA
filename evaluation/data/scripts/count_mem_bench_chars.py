from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
import requests
from huggingface_hub import hf_hub_download, snapshot_download


OUT_DIR = Path("benchmark_char_counts_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def char_len(x: Any) -> int:
    return len(x) if isinstance(x, str) else 0


def summarize(name: str, unit: str, counts: list[int]) -> dict[str, Any]:
    return {
        "dataset": name,
        "unit": unit,
        "n_units": len(counts),
        "min_chars": min(counts) if counts else 0,
        "max_chars": max(counts) if counts else 0,
        "mean_chars": round(mean(counts), 2) if counts else 0,
        "total_chars": sum(counts),
    }


def session_key_num(key: str) -> int:
    m = re.fullmatch(r"session_(\d+)", key)
    return int(m.group(1)) if m else 10**9


# -----------------------------
# LoCoMo
# Source: snap-research/locomo/data/locomo10.json
# Count only utterance turn["text"]
# -----------------------------

def download_locomo() -> Path:
    url = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
    path = OUT_DIR / "locomo10.json"

    if not path.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")

    return path


def count_locomo(path: Path) -> list[int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    counts: list[int] = []

    for sample in data:
        conv = sample.get("conversation", {})
        sample_chars = 0

        for key in sorted(conv.keys(), key=session_key_num):
            if not re.fullmatch(r"session_\d+", key):
                continue

            turns = conv.get(key, [])
            if not isinstance(turns, list):
                continue

            for turn in turns:
                if isinstance(turn, dict):
                    sample_chars += char_len(turn.get("text"))

        counts.append(sample_chars)

    return counts


# -----------------------------
# LongMemEval
# Source: xiaowu0162/longmemeval-cleaned
# Count only turn["content"] 
# -----------------------------

def download_longmemeval(filename: str) -> Path:
    path = Path(
        hf_hub_download(
            repo_id="xiaowu0162/longmemeval-cleaned",
            repo_type="dataset",
            filename=filename,
            local_dir=OUT_DIR / "longmemeval-cleaned",
        )
    )
    return path


def count_longmemeval(path: Path) -> list[int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    counts: list[int] = []

    for item in data:
        item_chars = 0

        for session in item.get("haystack_sessions", []):
            if not isinstance(session, list):
                continue

            for turn in session:
                if isinstance(turn, dict):
                    item_chars += char_len(turn.get("content"))

        counts.append(item_chars)

    return counts


# -----------------------------
# Mem-Gallery
# Source: Ethan-Bei/Mem-Gallery/data/dialog/*.json
# Count only user + assistant utterances.
# Exclude image_caption by default because it is not dialogue text.
# -----------------------------

def download_mem_gallery() -> Path:
    local_dir = snapshot_download(
        repo_id="Ethan-Bei/Mem-Gallery",
        repo_type="dataset",
        allow_patterns=["data/dialog/*.json"],
        local_dir=OUT_DIR / "Mem-Gallery",
    )
    return Path(local_dir) / "data" / "dialog"


def count_mem_gallery(dialog_dir: Path) -> list[int]:
    counts: list[int] = []

    for path in sorted(dialog_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        sample_chars = 0

        for session in data.get("multi_session_dialogues", []):
            for turn in session.get("dialogues", []):
                if isinstance(turn, dict):
                    sample_chars += char_len(turn.get("user"))
                    sample_chars += char_len(turn.get("assistant"))

        counts.append(sample_chars)

    return counts


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    rows: list[dict[str, Any]] = []

    # LoCoMo
    locomo_path = download_locomo()
    locomo_counts = count_locomo(locomo_path)
    rows.append(summarize("LoCoMo", "conversation", locomo_counts))

    # LongMemEval: output all three, but for table context-length comparison
    # you probably want longmemeval_m_cleaned.json.
    for filename in [
        "longmemeval_oracle.json",
        "longmemeval_s_cleaned.json",
        "longmemeval_m_cleaned.json",
    ]:
        lme_path = download_longmemeval(filename)
        lme_counts = count_longmemeval(lme_path)
        rows.append(summarize(f"LongMemEval/{filename}", "question_context", lme_counts))

    # Mem-Gallery
    mem_gallery_dir = download_mem_gallery()
    mem_gallery_counts = count_mem_gallery(mem_gallery_dir)
    rows.append(summarize("Mem-Gallery", "scenario", mem_gallery_counts))

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    out_path = OUT_DIR / "benchmark_char_counts.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()