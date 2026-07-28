import argparse
import json
from pathlib import Path
from evaluation.prompts import ANSWER_PROMPT_RU


def count_chars_per_conversation(data, w_role=False, w_prompt=False):
    results = []

    for item in data:
        conv = item.get("conversation", {})
        total_chars = 0

        for key, value in conv.items():
            if key.startswith("session_") and not key.endswith("_date_time"):
                if not isinstance(value, list):
                    continue

                for msg in value:
                    if not isinstance(msg, dict):
                        continue

                    speaker = msg.get("speaker") or ""
                    text = msg.get("text") or ""

                    if w_role:
                        text = f"{speaker}: {text}"

                    total_chars += len(text)

        if w_prompt:
            total_chars += len(ANSWER_PROMPT_RU)

        results.append(total_chars)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", required=True)
    parser.add_argument("--include_roles", action="store_true")
    parser.add_argument("--include_answ_prompt", action="store_true")
    args = parser.parse_args()

    path = Path(args.inp)
    data = json.loads(path.read_text(encoding="utf-8"))

    results = count_chars_per_conversation(
        data,
        args.include_roles,
        args.include_answ_prompt,
    )

    for i, val in enumerate(results):
        print(f"{i}: {val}")
        
    avg_val = sum(results) / len(results)
    min_val = min(results)
    max_val = max(results)

    print(f"Average chars per dialog: {avg_val:.2f}")
    print(f"Min chars per dialog: {min_val}")
    print(f"Max chars per dialog: {max_val}")

    print(f"\nTotal dialogs: {len(results)}")


if __name__ == "__main__":
    main()