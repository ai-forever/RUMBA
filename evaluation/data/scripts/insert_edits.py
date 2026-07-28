import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import openpyxl


# ===== НАСТРОЙКИ =====
INPUT_JSON_PATH = "evaluation/data/data_locomo_format.json"           # сюда подставь полный json на 85 объектов
INPUT_XLSX_PATH = "Вопрос-Ответ-Тип.xlsx"
SHEET_NAME = "Вопросы_ответы Лиза (копия)"
OUTPUT_JSON_PATH = "evaluation/data/data_locomo_format.json"


# ===== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ =====
def is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def format_excel_percent(value: Any) -> str:
    """
    Excel хранит 35% как 0.35.
    Возвращаем строку вида '35%' без артефактов float.
    """
    dec = Decimal(str(value)) * Decimal("100")
    dec = dec.normalize()

    # чтобы 35.0 -> 35
    if dec == dec.to_integral():
        return f"{dec.to_integral()}%"
    return f"{format(dec, 'f').rstrip('0').rstrip('.')}%"


def excel_cell_to_display_value(cell) -> Any:
    """
    Возвращает значение ячейки так, как оно должно интерпретироваться для этого скрипта.
    Особенно важно для процентов: 0.35 с форматом 0% -> '35%'
    """
    value = cell.value
    if value is None:
        return None

    number_format = str(cell.number_format or "")

    if "%" in number_format and isinstance(value, (int, float)):
        return format_excel_percent(value)

    return value


def read_excel_with_display_values(path: Path, sheet_name: str) -> pd.DataFrame:
    """
    Читает Excel через openpyxl, чтобы сохранить отображаемые значения
    для процентных ячеек.
    """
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
            value = excel_cell_to_display_value(ws.cell(row=row_idx, column=col_idx))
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


def normalize_evidence_from_excel(value: Any) -> list[str]:
    """
    Excel: 'D8, D11, D15' -> ['D8', 'D11', 'D15']
    """
    text = normalize_text(value)
    if not text:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def normalize_evidence_from_json(value: Any) -> list[str]:
    """
    JSON обычно хранит evidence как list[str].
    Но на всякий случай поддержим и строку.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_text(x) for x in value if normalize_text(x)]
    if isinstance(value, str):
        return normalize_evidence_from_excel(value)
    return [normalize_text(value)]


def evidence_to_json_format(value: Any) -> list[str]:
    """
    new_evidence из Excel -> формат JSON (list[str])
    """
    return normalize_evidence_from_excel(value)


def build_row_signature(row: pd.Series) -> tuple:
    return (
        int(row["conversation_idx"]),
        normalize_text(row["question"]),
        normalize_text(row["answer"]),
        normalize_text(row["category"]),
        tuple(normalize_evidence_from_excel(row["evidence"])),
    )


def build_qa_signature(dialogue_id: int, qa_item: dict) -> tuple:
    return (
        int(dialogue_id),
        normalize_text(qa_item.get("question")),
        normalize_text(qa_item.get("answer")),
        normalize_text(qa_item.get("category")),
        tuple(normalize_evidence_from_json(qa_item.get("evidence"))),
    )


# ===== ОСНОВНАЯ ЛОГИКА =====
def main():
    input_json_path = Path(INPUT_JSON_PATH)
    input_xlsx_path = Path(INPUT_XLSX_PATH)
    output_json_path = Path(OUTPUT_JSON_PATH)

    with input_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Ожидается, что полный JSON — это список объектов.")

    df = read_excel_with_display_values(input_xlsx_path, SHEET_NAME)

    required_columns = [
        "conversation_idx",
        "evidence",
        "question",
        "answer",
        "category",
        "new_question",
        "new_answer",
        "new_category",
        "new_evidence",
    ]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"В Excel не хватает колонок: {missing_columns}")

    # Индекс по dialogue_id
    data_by_dialogue_id = {}
    for obj in data:
        if "dialogue_id" not in obj:
            raise ValueError("В одном из объектов JSON нет поля dialogue_id")
        dialogue_id = int(obj["dialogue_id"])
        if dialogue_id in data_by_dialogue_id:
            raise ValueError(f"Повторяющийся dialogue_id в JSON: {dialogue_id}")
        data_by_dialogue_id[dialogue_id] = obj

    stats = {
        "question": 0,
        "answer": 0,
        "category": 0,
        "evidence": 0,
        "qa_items_modified": 0,
        "rows_processed": 0,
        "rows_not_found": 0,
        "rows_mismatch": 0,
    }

    not_found_rows = []
    mismatch_rows = []

    for excel_row_idx, row in df.iterrows():
        stats["rows_processed"] += 1

        if is_empty(row["conversation_idx"]):
            continue

        has_any_update = any(
            not is_empty(row[col])
            for col in ["new_question", "new_answer", "new_category", "new_evidence"]
        )
        if not has_any_update:
            continue

        dialogue_id = int(row["conversation_idx"])

        obj = data_by_dialogue_id.get(dialogue_id)
        if obj is None:
            stats["rows_not_found"] += 1
            not_found_rows.append(
                {
                    "excel_row": int(excel_row_idx) + 2,  # +2 потому что header + 0-based index
                    "conversation_idx": dialogue_id,
                    "reason": "dialogue_id not found in JSON",
                }
            )
            continue

        qa_list = obj.get("qa", [])
        if not isinstance(qa_list, list):
            raise ValueError(f"dialogue_id={dialogue_id}: поле qa должно быть списком")

        expected_signature = build_row_signature(row)

        matched_qa = None
        for qa_item in qa_list:
            qa_signature = build_qa_signature(dialogue_id, qa_item)
            if qa_signature == expected_signature:
                matched_qa = qa_item
                break

        if matched_qa is None:
            stats["rows_mismatch"] += 1
            mismatch_rows.append(
                {
                    "excel_row": int(excel_row_idx) + 2,
                    "conversation_idx": dialogue_id,
                    "question": normalize_text(row["question"]),
                    "answer": normalize_text(row["answer"]),
                    "category": normalize_text(row["category"]),
                    "evidence": normalize_evidence_from_excel(row["evidence"]),
                    "reason": "No QA item matched all old fields (question/answer/category/evidence)",
                }
            )
            continue

        item_modified = False

        # question
        if not is_empty(row["new_question"]):
            new_value = normalize_text(row["new_question"])
            if new_value != normalize_text(matched_qa.get("question")):
                matched_qa["question"] = new_value
                stats["question"] += 1
                item_modified = True

        # answer
        if not is_empty(row["new_answer"]):
            new_value = normalize_text(row["new_answer"])
            if new_value != normalize_text(matched_qa.get("answer")):
                matched_qa["answer"] = new_value
                stats["answer"] += 1
                item_modified = True

        # category
        if not is_empty(row["new_category"]):
            new_value = normalize_text(row["new_category"])
            if new_value != normalize_text(matched_qa.get("category")):
                matched_qa["category"] = new_value
                stats["category"] += 1
                item_modified = True

        # evidence
        if not is_empty(row["new_evidence"]):
            new_value = evidence_to_json_format(row["new_evidence"])
            if new_value != normalize_evidence_from_json(matched_qa.get("evidence")):
                matched_qa["evidence"] = new_value
                stats["evidence"] += 1
                item_modified = True

        if item_modified:
            stats["qa_items_modified"] += 1

    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    # ===== PRINT СТАТИСТИКИ =====
    print("=== PATCH STATS ===")
    print(f"Rows processed:       {stats['rows_processed']}")
    print(f"QA items modified:    {stats['qa_items_modified']}")
    print(f"Question edits:       {stats['question']}")
    print(f"Answer edits:         {stats['answer']}")
    print(f"Category edits:       {stats['category']}")
    print(f"Evidence edits:       {stats['evidence']}")
    print(f"Rows not found:       {stats['rows_not_found']}")
    print(f"Rows mismatch:        {stats['rows_mismatch']}")
    print(f"Output written to:    {output_json_path}")

    if not_found_rows:
        print("\n=== NOT FOUND ROWS ===")
        for x in not_found_rows[:20]:
            print(x)
        if len(not_found_rows) > 20:
            print(f"... and {len(not_found_rows) - 20} more")

    if mismatch_rows:
        print("\n=== MISMATCH ROWS ===")
        for x in mismatch_rows[:20]:
            print(x)
        if len(mismatch_rows) > 20:
            print(f"... and {len(mismatch_rows) - 20} more")


if __name__ == "__main__":
    main()