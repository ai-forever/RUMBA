import json
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ===== НАСТРОЙКИ =====
INPUT_JSON_PATH = "evaluation/data/data_locomo_format.json"
OUTPUT_XLSX_PATH = "evaluation/data/data_locomo_flat.xlsx"
SHEET_NAME = "Вопросы_ответы"


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_evidence(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(normalize_text(x) for x in value if normalize_text(x))
    return normalize_text(value)


def build_dataframe(data: list[dict]) -> pd.DataFrame:
    rows = []

    for dialogue_obj in data:
        conversation_idx = dialogue_obj.get("dialogue_id", "")
        qa_list = dialogue_obj.get("qa", [])

        if not isinstance(qa_list, list):
            continue

        user_id = f"user_{conversation_idx}"

        for i, qa_item in enumerate(qa_list, start=1):
            if not isinstance(qa_item, dict):
                continue

            qa_id = f"{conversation_idx}|q{i}"

            rows.append(
                {
                    "id": qa_id,
                    "conversation_idx": conversation_idx,
                    "user_id": user_id,
                    "evidence": normalize_evidence(qa_item.get("evidence")),
                    "question_date": normalize_text(qa_item.get("question_date")),
                    "question": normalize_text(qa_item.get("question")),
                    "answer": normalize_text(qa_item.get("answer")),
                    "category": normalize_text(qa_item.get("category")),
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "id",
            "conversation_idx",
            "user_id",
            "evidence",
            "question_date",
            "question",
            "answer",
            "category",
        ],
    )


def apply_google_sheets_style(ws) -> None:
    # Цвета близкие к Google Sheets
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

    # Заголовок
    for col in range(1, max_col + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_alignment
        cell.border = cell_border

    # Тело таблицы
    for row in range(2, max_row + 1):
        fill = even_row_fill if row % 2 == 0 else odd_row_fill
        for col in range(1, max_col + 1):
            cell = ws.cell(row=row, column=col)
            cell.fill = fill
            cell.font = body_font
            cell.alignment = body_alignment
            cell.border = cell_border

    # Закрепить заголовок
    ws.freeze_panes = "A2"

    # Фильтр
    ws.auto_filter.ref = ws.dimensions

    # Высота строк
    ws.row_dimensions[1].height = 24

    # Ширины колонок
    preferred_widths = {
        "A": 14,   # id
        "B": 18,   # conversation_idx
        "C": 16,   # user_id
        "D": 24,   # evidence
        "E": 20,   # question_date
        "F": 50,   # question
        "G": 50,   # answer
        "H": 28,   # category
    }

    for col_letter, width in preferred_widths.items():
        ws.column_dimensions[col_letter].width = width

    # На случай если колонок станет больше/поменяется порядок
    for col_idx in range(1, max_col + 1):
        col_letter = get_column_letter(col_idx)
        if col_letter in preferred_widths:
            continue

        max_length = 0
        for row in range(1, max_row + 1):
            value = ws.cell(row=row, column=col_idx).value
            if value is not None:
                max_length = max(max_length, len(str(value)))
        ws.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 60)


def main():
    input_json_path = Path(INPUT_JSON_PATH)
    output_xlsx_path = Path(OUTPUT_XLSX_PATH)

    with input_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Ожидается, что JSON — это список объектов верхнего уровня.")

    df = build_dataframe(data)

    with pd.ExcelWriter(output_xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=SHEET_NAME, index=False)

        ws = writer.sheets[SHEET_NAME]
        apply_google_sheets_style(ws)

    print(f"Saved {len(df)} rows to: {output_xlsx_path}")


if __name__ == "__main__":
    main()