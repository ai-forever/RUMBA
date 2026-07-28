import json
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ===== НАСТРОЙКИ =====
INPUT_JSON_RU_PATH = "evaluation/data/data_locomo_format.json"
INPUT_JSON_EN_PATH = "evaluation/data/data_locomo_format_en.json"
OUTPUT_XLSX_PATH = "evaluation/data/data_locomo_parallel_flat.xlsx"
SHEET_NAME = "QA_parallel"


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_evidence_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        result = []
        for item in value:
            item_str = normalize_text(item)
            if item_str:
                result.append(item_str)
        return result

    value_str = normalize_text(value)
    return [value_str] if value_str else []


def normalize_evidence_str(value: Any) -> str:
    return ", ".join(normalize_evidence_list(value))


def evidence_to_session_key(evidence_item: str) -> str | None:
    """
    'D4' -> 'session_4'
    """
    evidence_item = normalize_text(evidence_item)
    if not evidence_item:
        return None
    if not evidence_item.startswith("D"):
        return None

    num_part = evidence_item[1:]
    if not num_part.isdigit():
        return None

    return f"session_{num_part}"


def session_to_json_string(conversation_obj: dict, session_key: str) -> str:
    """
    Возвращает session_x как JSON-строку без дополнительного форматирования.
    Если сессия не найдена — пустая строка.
    """
    session_value = conversation_obj.get(session_key)
    if session_value is None:
        return ""

    return json.dumps(session_value, ensure_ascii=False)


def validate_parallel_datasets(ru_data: list[dict], en_data: list[dict]) -> None:
    if len(ru_data) != len(en_data):
        raise ValueError(
            f"Количество диалогов не совпадает: ru={len(ru_data)}, en={len(en_data)}"
        )

    for idx, (ru_dialogue, en_dialogue) in enumerate(zip(ru_data, en_data)):
        ru_id = ru_dialogue.get("dialogue_id")
        en_id = en_dialogue.get("dialogue_id")

        if ru_id != en_id:
            raise ValueError(
                f"dialogue_id не совпадает на позиции {idx}: ru={ru_id}, en={en_id}"
            )

        ru_qa = ru_dialogue.get("qa", [])
        en_qa = en_dialogue.get("qa", [])

        if len(ru_qa) != len(en_qa):
            raise ValueError(
                f"Количество qa не совпадает в dialogue_id={ru_id}: "
                f"ru={len(ru_qa)}, en={len(en_qa)}"
            )


def build_dataframe(ru_data: list[dict], en_data: list[dict]) -> pd.DataFrame:
    rows = []
    max_evidence_count = 0

    for ru_dialogue, en_dialogue in zip(ru_data, en_data):
        conversation_idx = ru_dialogue.get("dialogue_id", "")
        ru_qa_list = ru_dialogue.get("qa", [])
        en_qa_list = en_dialogue.get("qa", [])
        en_conversation = en_dialogue.get("conversation", {})

        if not isinstance(ru_qa_list, list) or not isinstance(en_qa_list, list):
            continue

        user_id = f"user_{conversation_idx}"

        for i, (ru_qa_item, en_qa_item) in enumerate(zip(ru_qa_list, en_qa_list), start=1):
            if not isinstance(ru_qa_item, dict) or not isinstance(en_qa_item, dict):
                continue

            evidence_list = normalize_evidence_list(ru_qa_item.get("evidence"))
            max_evidence_count = max(max_evidence_count, len(evidence_list))

            qa_id = f"{conversation_idx}|q{i}"

            row = {
                "id": qa_id,
                "conversation_idx": conversation_idx,
                "user_id": user_id,
                "evidence": normalize_evidence_str(ru_qa_item.get("evidence")),
                "question_date": normalize_text(ru_qa_item.get("question_date")),
                "question_ru": normalize_text(ru_qa_item.get("question")),
                "answer_ru": normalize_text(ru_qa_item.get("answer")),
                "question_en": normalize_text(en_qa_item.get("question")),
                "answer_en": normalize_text(en_qa_item.get("answer")),
                "category": normalize_text(ru_qa_item.get("category")),
            }

            for ev_idx, evidence_item in enumerate(evidence_list, start=1):
                session_key = evidence_to_session_key(evidence_item)
                row[f"evidence_session_{ev_idx}"] = (
                    session_to_json_string(en_conversation, session_key) if session_key else ""
                )

            rows.append(row)

    base_columns = [
        "id",
        "conversation_idx",
        "user_id",
        "evidence",
        "question_date",
        "question_ru",
        "answer_ru",
        "question_en",
        "answer_en",
        "category",
    ]

    evidence_columns = [
        f"evidence_session_{i}" for i in range(1, max_evidence_count + 1)
    ]

    df = pd.DataFrame(rows)

    for col in evidence_columns:
        if col not in df.columns:
            df[col] = ""

    df = df[base_columns + evidence_columns]
    return df


def apply_google_sheets_style(ws) -> None:
    header_fill = PatternFill(fill_type="solid", start_color="5F6368", end_color="5F6368")
    odd_row_fill = PatternFill(fill_type="solid", start_color="FFFFFF", end_color="FFFFFF")
    even_row_fill = PatternFill(fill_type="solid", start_color="F8FBFF", end_color="F8FBFF")

    header_font = Font(bold=True, color="FFFFFF")
    body_font = Font(color="202124")

    thin_gray = Side(style="thin", color="DADCE0")
    cell_border = Border(left=thin_gray, right=thin_gray, top=thin_gray, bottom=thin_gray)

    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    body_alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

    max_row = ws.max_row
    max_col = ws.max_column

    for col in range(1, max_col + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_alignment
        cell.border = cell_border

    for row in range(2, max_row + 1):
        fill = even_row_fill if row % 2 == 0 else odd_row_fill
        for col in range(1, max_col + 1):
            cell = ws.cell(row=row, column=col)
            cell.fill = fill
            cell.font = body_font
            cell.alignment = body_alignment
            cell.border = cell_border

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 24

    preferred_widths = {
        "A": 14,   # id
        "B": 18,   # conversation_idx
        "C": 16,   # user_id
        "D": 20,   # evidence
        "E": 22,   # question_date
        "F": 45,   # question_ru
        "G": 45,   # answer_ru
        "H": 45,   # question_en
        "I": 45,   # answer_en
        "J": 28,   # category
    }

    for col_letter, width in preferred_widths.items():
        ws.column_dimensions[col_letter].width = width

    for col_idx in range(1, max_col + 1):
        col_letter = get_column_letter(col_idx)
        if col_letter in preferred_widths:
            continue

        header_value = ws.cell(row=1, column=col_idx).value
        if isinstance(header_value, str) and header_value.startswith("evidence_session_"):
            ws.column_dimensions[col_letter].width = 80
            continue

        max_length = 0
        for row in range(1, max_row + 1):
            value = ws.cell(row=row, column=col_idx).value
            if value is not None:
                max_length = max(max_length, len(str(value)))
        ws.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 60)


def main():
    ru_path = Path(INPUT_JSON_RU_PATH)
    en_path = Path(INPUT_JSON_EN_PATH)
    output_xlsx_path = Path(OUTPUT_XLSX_PATH)

    with ru_path.open("r", encoding="utf-8") as f:
        ru_data = json.load(f)

    with en_path.open("r", encoding="utf-8") as f:
        en_data = json.load(f)

    if not isinstance(ru_data, list):
        raise ValueError("RU JSON должен быть списком объектов верхнего уровня.")
    if not isinstance(en_data, list):
        raise ValueError("EN JSON должен быть списком объектов верхнего уровня.")

    validate_parallel_datasets(ru_data, en_data)
    df = build_dataframe(ru_data, en_data)

    with pd.ExcelWriter(output_xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=SHEET_NAME, index=False)
        ws = writer.sheets[SHEET_NAME]
        apply_google_sheets_style(ws)

    print(f"Saved {len(df)} rows to: {output_xlsx_path}")


if __name__ == "__main__":
    main()