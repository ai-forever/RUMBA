import os
import re
from datetime import datetime
from collections import Counter, defaultdict
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

ISO_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T")


def extract_timestamp(payload: dict):
    """
    Попробовать найти timestamp в типовых местах payload.
    При необходимости расширь под свой формат.
    """
    if not isinstance(payload, dict):
        return None

    if "timestamp" in payload:
        return payload.get("timestamp")

    md = payload.get("metadata")
    if isinstance(md, dict) and "timestamp" in md:
        return md.get("timestamp")

    meta = payload.get("meta")
    if isinstance(meta, dict) and "timestamp" in meta:
        return meta.get("timestamp")

    return None


def is_valid_iso(ts) -> tuple[bool, str | None]:
    """
    (ok, reason_if_invalid)
    Поддерживает 'Z' на конце.
    """
    if ts is None:
        return False, "missing"

    if not isinstance(ts, str):
        return False, f"not_a_string:{type(ts).__name__}"

    s = ts.strip()
    if not s:
        return False, "empty"

    # Быстро ловим мусор типа '2025-03-dT...'
    if not ISO_PREFIX_RE.match(s):
        return False, "bad_prefix"

    # datetime.fromisoformat не принимает 'Z'
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"

    try:
        datetime.fromisoformat(s)
        return True, None
    except Exception as e:
        return False, f"fromisoformat:{e.__class__.__name__}"


def count_samples_by_user(
    collection_name=os.getenv("QDRANT_ZVER_TEST_COLLECTION_NAME"),
    host=os.getenv("QDRANT_HOST", "localhost"),
    port=int(os.getenv("QDRANT_PORT", "6333")),
    limit=500,
    max_examples_per_reason=5,
):
    print("Collection:", collection_name)
    client = QdrantClient(host=host, port=port)

    user_counter = Counter()
    next_page = None

    # Для ошибок timestamp
    ts_invalid_counter = Counter()                      # reason -> count
    ts_invalid_examples = defaultdict(list)             # reason -> [(point_id, ts, user_id), ...]
    users_with_ts_errors = set()                        # все уникальные user_id с ошибкой
    users_with_ts_errors_by_reason = defaultdict(set)   # reason -> set(user_id)

    scanned = 0
    valid_ts = 0

    while True:
        points, next_page = client.scroll(
            collection_name=collection_name,
            limit=limit,
            with_payload=True,
            offset=next_page
        )

        for p in points:
            scanned += 1
            payload = p.payload or {}

            user_id = payload.get("user_id")
            if user_id:
                user_counter[user_id] += 1

            ts = extract_timestamp(payload)
            ok, reason = is_valid_iso(ts)
            if ok:
                valid_ts += 1
                # print(p)
            else:
                ts_invalid_counter[reason] += 1
                # if user_id and 'assistant' not in user_id:
                if user_id:
                    # if int(user_id.split("_")[1]) < 20:
                    print(p)
                    users_with_ts_errors.add(user_id)
                    users_with_ts_errors_by_reason[reason].add(user_id)

                if len(ts_invalid_examples[reason]) < max_examples_per_reason:
                    ts_invalid_examples[reason].append((str(p.id), ts, user_id))

        if next_page is None:
            break

    # Сортировка юзеров как у тебя была (по суффиксу _N)
    sorted_counts = sorted(
        user_counter.items(),
        key=lambda kv: int(kv[0].split("_")[1]) if "_" in kv[0] and kv[0].split("_")[1].isdigit() else float("inf")
    )

    print("\nSamples per user:")
    for user, count in sorted_counts:
        print(f"{user}: {count}")

    print("\nTotal unique users:", len(sorted_counts))

    # Отчёт по timestamp
    print("\nTimestamp validation summary:")
    print(f"Total points scanned: {scanned}")
    print(f"Valid timestamps:     {valid_ts}")
    print(f"Invalid timestamps:   {scanned - valid_ts}")

    if ts_invalid_counter:
        print("\nInvalid timestamp reasons (counts):")
        for reason, cnt in ts_invalid_counter.most_common():
            print(f"- {reason}: {cnt}")

        print("\nExamples (up to", max_examples_per_reason, "per reason):")
        for reason, examples in ts_invalid_examples.items():
            print(f"\nReason: {reason}")
            for point_id, ts, uid in examples:
                print(f"  point_id={point_id} user_id={uid} timestamp={ts!r}")

        # ВАЖНОЕ: все уникальные юзеры с ошибками
        print("\nUsers with malformed timestamps (unique):", len(users_with_ts_errors))
        for uid in sorted(
            users_with_ts_errors,
            key=lambda x: int(x.split("_")[1]) if "_" in x and x.split("_")[1].isdigit() else float("inf")
        ):
            print(uid)

        # (Опционально) разбивка по причине
        print("\nUsers with malformed timestamps by reason:")
        for reason, uids in users_with_ts_errors_by_reason.items():
            print(f"\nReason: {reason} (unique users: {len(uids)})")
            for uid in sorted(
                uids,
                key=lambda x: int(x.split("_")[1]) if "_" in x and x.split("_")[1].isdigit() else float("inf")
            ):
                print(f"  {uid}")

    return sorted_counts


if __name__ == "__main__":
    count_samples_by_user()
