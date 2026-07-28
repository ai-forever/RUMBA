import json
import logging
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


# ====== НАСТРОЙКИ ======
XLSX_PATH = Path("evaluation/data/Вопрос-Ответ-Тип-2.xlsx")
SHEET_NAME = "Вопросы_ответы final final инна"
JSON_PATH = Path("evaluation/data/data_locomo_format_en.json")

# можно сохранить в новый файл, чтобы не затереть исходник
OUTPUT_JSON_PATH = Path("evaluation/data/data_locomo_format_en.json")

# backup исходного json
MAKE_BACKUP = True

# лог
LOG_PATH = Path("apply_excel_fixes.log")
# =======================


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("apply_excel_fixes")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


logger = setup_logger()


def normalize_cell(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value if value else None
    value = str(value).strip()
    return value if value else None


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_qa_index(dataset: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """
    Индекс вида:
    {
        "35|q2": <qa_object>,
        ...
    }

    Ожидается, что в dataset у каждого dialogue есть:
    - dialogue_id
    - qa: list
    """
    index: dict[str, dict[str, Any]] = {}

    for dialogue in dataset:
        dialogue_id = dialogue.get("dialogue_id")
        qa_list = dialogue.get("qa", [])

        if dialogue_id is None:
            continue
        if not isinstance(qa_list, list):
            continue

        for i, qa_obj in enumerate(qa_list, start=1):
            qa_id = f"{dialogue_id}|q{i}"
            if qa_id in index:
                raise ValueError(f"Дублирующийся qa id в json: {qa_id}")
            index[qa_id] = qa_obj

    return index


def require_headers(header_to_col: dict[str, int], required_headers: list[str]) -> None:
    missing = [h for h in required_headers if h not in header_to_col]
    if missing:
        raise ValueError(f"В Excel отсутствуют обязательные колонки: {missing}")


def get_str_cell(ws, row_idx: int, header_to_col: dict[str, int], header_name: str) -> str | None:
    return normalize_cell(ws.cell(row=row_idx, column=header_to_col[header_name]).value)


def main() -> None:
    logger.info("Старт обработки")
    logger.info("Excel: %s", XLSX_PATH)
    logger.info("Sheet: %s", SHEET_NAME)
    logger.info("JSON: %s", JSON_PATH)
    logger.info("Output JSON: %s", OUTPUT_JSON_PATH)

    if not XLSX_PATH.exists():
        raise FileNotFoundError(f"Не найден Excel файл: {XLSX_PATH}")

    if not JSON_PATH.exists():
        raise FileNotFoundError(f"Не найден JSON файл: {JSON_PATH}")

    wb = load_workbook(XLSX_PATH, data_only=False)
    if SHEET_NAME not in wb.sheetnames:
        raise ValueError(f"Лист '{SHEET_NAME}' не найден. Доступные листы: {wb.sheetnames}")
    ws = wb[SHEET_NAME]

    dataset = load_json(JSON_PATH)
    if not isinstance(dataset, list):
        raise ValueError("Ожидался top-level list в JSON")

    qa_index = build_qa_index(dataset)
    logger.info("Всего QA в JSON: %d", len(qa_index))

    if MAKE_BACKUP:
        backup_path = JSON_PATH.with_suffix(JSON_PATH.suffix + ".bak")
        save_json(backup_path, dataset)
        logger.info("Backup сохранен: %s", backup_path)

    headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    header_to_col: dict[str, int] = {}
    for idx, header in enumerate(headers, start=1):
        if header is not None:
            header_to_col[str(header).strip()] = idx

    required_headers = [
        "id",
        "category_new",
        "subcategory",
        "subsubcategory",
        "text_temporal_expression",
    ]
    require_headers(header_to_col, required_headers)

    fields_to_apply = [
        ("category_new", "category"),
        ("subcategory", "subcategory"),
        ("subsubcategory", "subsubcategory"),
        ("text_temporal_expression", "text_temporal_expression"),
    ]

    # сколько непустых строк в excel по каждой колонке = сколько нужно применить
    required_counts: dict[str, int] = {excel_col: 0 for excel_col, _ in fields_to_apply}

    # сколько реально применили
    applied_counts: dict[str, int] = {excel_col: 0 for excel_col, _ in fields_to_apply}

    # строки с проблемами
    not_found_ids: list[str] = []
    duplicate_ids_in_excel: dict[str, list[int]] = {}
    seen_excel_ids: dict[str, list[int]] = {}

    total_rows_with_any_changes = 0

    logger.info("Начинаю предварительный проход по Excel для подсчета необходимых изменений")

    for row_idx in range(2, ws.max_row + 1):
        qa_id = get_str_cell(ws, row_idx, header_to_col, "id")
        if not qa_id:
            continue

        seen_excel_ids.setdefault(qa_id, []).append(row_idx)

        any_change_in_row = False
        for excel_col, _json_field in fields_to_apply:
            value = get_str_cell(ws, row_idx, header_to_col, excel_col)
            if value:
                required_counts[excel_col] += 1
                any_change_in_row = True

        if any_change_in_row:
            total_rows_with_any_changes += 1

    for qa_id, rows in seen_excel_ids.items():
        if len(rows) > 1:
            duplicate_ids_in_excel[qa_id] = rows

    logger.info("===== ТРЕБУЕМЫЕ ИЗМЕНЕНИЯ ПО EXCEL =====")
    for excel_col, _json_field in fields_to_apply:
        logger.info("%s: %d", excel_col, required_counts[excel_col])
    logger.info("Строк с хотя бы одним изменением: %d", total_rows_with_any_changes)

    if duplicate_ids_in_excel:
        logger.warning("Найдены дублирующиеся id в Excel:")
        for qa_id, rows in duplicate_ids_in_excel.items():
            logger.warning("id=%s, rows=%s", qa_id, rows)

    logger.info("Начинаю применение изменений")

    for row_idx in range(2, ws.max_row + 1):
        qa_id = get_str_cell(ws, row_idx, header_to_col, "id")
        if not qa_id:
            continue

        qa_obj = qa_index.get(qa_id)
        if qa_obj is None:
            # если по этой строке есть непустые поля изменений — это проблема
            has_any_requested_change = any(
                get_str_cell(ws, row_idx, header_to_col, excel_col)
                for excel_col, _ in fields_to_apply
            )
            if has_any_requested_change:
                not_found_ids.append(f"{qa_id} (row {row_idx})")
                logger.error("ID не найден в JSON: %s (row %d)", qa_id, row_idx)
            continue

        for excel_col, json_field in fields_to_apply:
            new_value = get_str_cell(ws, row_idx, header_to_col, excel_col)
            if not new_value:
                continue

            old_value = qa_obj.get(json_field)

            qa_obj[json_field] = new_value
            applied_counts[excel_col] += 1

            logger.info(
                "row=%d id=%s field=%s old=%r new=%r",
                row_idx,
                qa_id,
                json_field,
                old_value,
                new_value,
            )

    logger.info("Изменения применены, сохраняю JSON")
    save_json(OUTPUT_JSON_PATH, dataset)
    logger.info("Сохранено: %s", OUTPUT_JSON_PATH)

    logger.info("===== ФАКТИЧЕСКИ ПРИМЕНЕННЫЕ ИЗМЕНЕНИЯ =====")
    for excel_col, _json_field in fields_to_apply:
        logger.info("%s: %d", excel_col, applied_counts[excel_col])

    if not_found_ids:
        logger.error("Найдены id из Excel, которых нет в JSON: %d", len(not_found_ids))
        for item in not_found_ids:
            logger.error("NOT FOUND: %s", item)

    logger.info("===== ПРОВЕРКА =====")
    mismatches = []

    for excel_col, _json_field in fields_to_apply:
        required_count = required_counts[excel_col]
        applied_count = applied_counts[excel_col]

        if required_count != applied_count:
            mismatches.append((excel_col, required_count, applied_count))
            logger.error(
                "НЕСОВПАДЕНИЕ: %s | required=%d | applied=%d",
                excel_col,
                required_count,
                applied_count,
            )
        else:
            logger.info(
                "OK: %s | required=%d | applied=%d",
                excel_col,
                required_count,
                applied_count,
            )

    if duplicate_ids_in_excel:
        logger.warning(
            "Внимание: в Excel есть дубли id. Это не блокирует выполнение, но может означать повторные правки одного и того же QA."
        )

    if not_found_ids:
        raise RuntimeError(
            "Проверка не пройдена: есть id из Excel, которых не нашлось в JSON. "
            "Смотри лог apply_excel_fixes.log"
        )

    if mismatches:
        mismatch_text = "; ".join(
            f"{col}: required={req}, applied={app}"
            for col, req, app in mismatches
        )
        raise RuntimeError(
            f"Проверка не пройдена: количество необходимых и применённых изменений не совпадает. {mismatch_text}"
        )

    logger.info("Проверка пройдена успешно: все необходимые изменения были внесены")
    logger.info("Готово")


if __name__ == "__main__":
    main()