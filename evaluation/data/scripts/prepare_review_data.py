"""Build local evaluation configurations from the bundled source JSON files."""
from pathlib import Path
import json

import pyarrow as pa
import pyarrow.parquet as pq
from itertools import islice
from evaluation.data.scripts.flatten_to_hf_jsonl import (
    convert_conversation, convert_evidence, conversation_to_payload,
)


def rows(source):
    for idx, item in enumerate(source):
        user_id, _, _ = conversation_to_payload(item, idx)
        conversation = convert_conversation(item.get("conversation", {}))
        for qi, qa in enumerate(item.get("qa") or []):
            yield {
                "id": f"{idx}|q{qi}", "conversation_idx": idx,
                "user_id": user_id,
                **{key: qa.get(key, "") for key in (
                    "question", "answer", "category", "subcategory",
                    "subsubcategory", "text_temporal_expression",
                )},
                "evidence": convert_evidence(qa.get("evidence", [])),
                "question_date": qa.get("question_date"),
                "conversation": conversation,
            }


def main():
    data_dir = Path(__file__).resolve().parents[1]
    output = data_dir / "review_hf"
    configs = []
    for language, filename in (
        ("ru", "data_locomo_format.json"),
        ("en", "data_locomo_format_en.json"),
    ):
        with (data_dir / filename).open(encoding="utf-8") as stream:
            source = json.load(stream)
        target = output / language / "test.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([
            ("id", pa.string()), ("conversation_idx", pa.int64()),
            ("user_id", pa.string()),
            *[(key, pa.string()) for key in (
                "question", "answer", "category", "subcategory", "subsubcategory",
                "text_temporal_expression",
            )],
            ("evidence", pa.list_(pa.int64())), ("question_date", pa.string()),
            ("conversation", pa.list_(pa.struct([
                ("session_idx", pa.int64()), ("session_datetime", pa.string()),
                ("conversation", pa.list_(pa.struct([
                    ("role", pa.string()), ("message", pa.string()),
                ]))),
            ]))),
        ])
        iterator = iter(rows(source))
        count = 0
        temporary = target.with_suffix(".tmp")
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            while batch := list(islice(iterator, 16)):
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                count += len(batch)
        temporary.replace(target)
        configs.append(
            f"- config_name: {language}\n  data_files:\n"
            f"  - split: test\n    path: {language}/test.parquet\n"
        )
        print(f"{language}: {count} evaluation rows")
    (output / "README.md").write_text(
        "---\nconfigs:\n" + "".join(configs) + "---\nLocal evaluation data.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
