import json
import math
import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import openpyxl


def is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def read_excel_with_display_values(path: Path, sheet_name: str) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[sheet_name]

    headers = [cell.value for cell in ws[1]]
    rows = []

    for row_idx in range(2, ws.max_row + 1):
        row_dict = {}
        is_row_empty = True

        for col_idx, header in enumerate(headers, start=1):
            if header is None:
                continue
            value = ws.cell(row=row_idx, column=col_idx).value
            row_dict[header] = value
            if value not in (None, ""):
                is_row_empty = False

        if not is_row_empty:
            rows.append(row_dict)

    return pd.DataFrame(rows)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def get_dialogue_id(obj: dict, fallback_idx: int) -> int:
    if "dialogue_id" in obj:
        return int(obj["dialogue_id"])
    return fallback_idx


def build_row_signature(row: pd.Series) -> tuple[int, str, str]:
    return (
        int(row["conversation_idx"]),
        normalize_text(row["question_en"]),
        normalize_text(row["answer_en"]),
    )


def build_qa_signature(dialogue_id: int, qa_item: dict) -> tuple[int, str, str]:
    return (
        int(dialogue_id),
        normalize_text(qa_item.get("question")),
        normalize_text(qa_item.get("answer")),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--input_xlsx", required=True)
    parser.add_argument("--sheet", default="translation_edited")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    input_json_path = Path(args.input_json)
    input_xlsx_path = Path(args.input_xlsx)
    output_json_path = Path(args.output_json)

    with input_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected JSON root to be a list.")

    df = read_excel_with_display_values(input_xlsx_path, args.sheet)

    required_columns = [
        "conversation_idx",
        "question_en",
        "answer_en",
        "question_en_new",
        "answer_en_new",
    ]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required Excel columns: {missing_columns}")

    stats = {
        "rows_processed": 0,
        "rows_with_any_update": 0,
        "question_en_new_filled": 0,
        "answer_en_new_filled": 0,
        "question_assigned": 0,
        "answer_assigned": 0,
        "question_changed": 0,
        "answer_changed": 0,
        "qa_items_touched": 0,
    }

    not_found_rows = []
    ambiguous_rows = []

    qa_index: dict[tuple[int, str, str], list[dict]] = {}

    for obj_idx, obj in enumerate(data):
        dialogue_id = get_dialogue_id(obj, obj_idx)
        qa_list = obj.get("qa", [])
        if not isinstance(qa_list, list):
            raise ValueError(f"dialogue_id={dialogue_id}: qa is not a list")

        for qa_item in qa_list:
            sig = build_qa_signature(dialogue_id, qa_item)
            qa_index.setdefault(sig, []).append(qa_item)

    for excel_row_idx, row in df.iterrows():
        stats["rows_processed"] += 1

        has_new_question = not is_empty(row["question_en_new"])
        has_new_answer = not is_empty(row["answer_en_new"])

        if has_new_question:
            stats["question_en_new_filled"] += 1
        if has_new_answer:
            stats["answer_en_new_filled"] += 1

        if not (has_new_question or has_new_answer):
            continue

        stats["rows_with_any_update"] += 1

        expected_signature = build_row_signature(row)
        matched_items = qa_index.get(expected_signature, [])

        if not matched_items:
            not_found_rows.append(
                {
                    "excel_row": int(excel_row_idx) + 2,
                    "conversation_idx": int(row["conversation_idx"]),
                    "question_en": normalize_text(row["question_en"]),
                    "answer_en": normalize_text(row["answer_en"]),
                    "reason": "No QA item matched conversation_idx + question_en + answer_en",
                }
            )
            continue

        if len(matched_items) > 1:
            ambiguous_rows.append(
                {
                    "excel_row": int(excel_row_idx) + 2,
                    "conversation_idx": int(row["conversation_idx"]),
                    "question_en": normalize_text(row["question_en"]),
                    "answer_en": normalize_text(row["answer_en"]),
                    "matches": len(matched_items),
                    "reason": "Matched more than one QA item",
                }
            )
            continue

        matched_qa = matched_items[0]
        touched = False

        if has_new_question:
            old_value = normalize_text(matched_qa.get("question"))
            new_value = normalize_text(row["question_en_new"])
            matched_qa["question"] = new_value
            stats["question_assigned"] += 1
            touched = True
            if new_value != old_value:
                stats["question_changed"] += 1

        if has_new_answer:
            old_value = normalize_text(matched_qa.get("answer"))
            new_value = normalize_text(row["answer_en_new"])
            matched_qa["answer"] = new_value
            stats["answer_assigned"] += 1
            touched = True
            if new_value != old_value:
                stats["answer_changed"] += 1

        if touched:
            stats["qa_items_touched"] += 1

    if not_found_rows or ambiguous_rows:
        print("=== PATCH STATS ===")
        print(f"Rows processed:            {stats['rows_processed']}")
        print(f"Rows with any update:      {stats['rows_with_any_update']}")
        print(f"question_en_new filled:    {stats['question_en_new_filled']}")
        print(f"answer_en_new filled:      {stats['answer_en_new_filled']}")
        print(f"Question assigned:         {stats['question_assigned']}")
        print(f"Answer assigned:           {stats['answer_assigned']}")
        print(f"Question changed:          {stats['question_changed']}")
        print(f"Answer changed:            {stats['answer_changed']}")
        print(f"QA items touched:          {stats['qa_items_touched']}")
        print(f"Rows not found:            {len(not_found_rows)}")
        print(f"Rows ambiguous:            {len(ambiguous_rows)}")

        if not_found_rows:
            print("\n=== NOT FOUND ROWS ===")
            for x in not_found_rows[:20]:
                print(x)
            if len(not_found_rows) > 20:
                print(f"... and {len(not_found_rows) - 20} more")

        if ambiguous_rows:
            print("\n=== AMBIGUOUS ROWS ===")
            for x in ambiguous_rows[:20]:
                print(x)
            if len(ambiguous_rows) > 20:
                print(f"... and {len(ambiguous_rows) - 20} more")

        raise ValueError(
            "Patch aborted: some Excel rows could not be matched uniquely. "
            "Fix not_found/ambiguous rows first."
        )

    if args.dry_run:
        print("DRY RUN enabled: no output file written.")
    else:
        with output_json_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    print("=== PATCH STATS ===")
    print(f"Rows processed:            {stats['rows_processed']}")
    print(f"Rows with any update:      {stats['rows_with_any_update']}")
    print(f"question_en_new filled:    {stats['question_en_new_filled']}")
    print(f"answer_en_new filled:      {stats['answer_en_new_filled']}")
    print(f"Question assigned:         {stats['question_assigned']}")
    print(f"Answer assigned:           {stats['answer_assigned']}")
    print(f"Question changed:          {stats['question_changed']}")
    print(f"Answer changed:            {stats['answer_changed']}")
    print(f"QA items touched:          {stats['qa_items_touched']}")

    if args.dry_run:
        print("No file written because --dry_run was used.")
    else:
        print(f"Output written to:         {output_json_path}")


if __name__ == "__main__":
    main()