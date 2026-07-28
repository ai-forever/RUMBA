from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import random
import sys
import math
from dataclasses import dataclass
from typing import Any, Dict, List
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MEAN_SESSION_LENGTH = 9

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class SimpleJSONCache:
    """
    Persistent cache: key -> translation result.
    Helps with reruns / retries / identical duplicates.
    """

    def __init__(self, path: str):
        self.path = path
        self.data: Dict[str, Any] = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {}

    def get(self, key: str) -> Any:
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def flush(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)


def iter_session_keys(conv: Dict[str, Any]) -> List[str]:
    keys: List[str] = []
    for k in conv.keys():
        if k.startswith("session_") and k[len("session_") :].isdigit():
            keys.append(k)
    keys.sort(key=lambda x: int(x.split("_")[1]))
    return keys


@dataclass
class QATask:
    item_idx: int
    qa_idx: int
    question_ru: str
    answer_ru: str
    cache_key: str


@dataclass
class SessionTask:
    item_idx: int
    session_key: str
    items_ru: List[Dict[str, str]]  # [{"dia_id","speaker","text"}...]
    cache_key: str


async def with_retries(coro_factory, *, max_retries: int = 8, base_delay: float = 0.8):
    """
    Generic retry wrapper with exponential backoff + jitter.
    Retries on transient exceptions (rate limits, timeouts, etc.).
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return await coro_factory()
        except Exception as e:
            last_err = e
            delay = min(base_delay * (2 ** (attempt - 1)), 20.0) + random.uniform(0, 0.4)
            await asyncio.sleep(delay)

    raise RuntimeError(
        f"Failed after {max_retries} retries. Last error: {last_err}"
    ) from last_err


def qa_response_schema() -> Dict[str, Any]:
    # Strict JSON: {"question_en": "...", "answer_en": "..."}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "qa_pair_translation",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question_en": {"type": "string"},
                    "answer_en": {"type": "string"},
                },
                "required": ["question_en", "answer_en"],
            },
        },
    }


def session_response_schema() -> Dict[str, Any]:
    # Strict JSON: {"items":[{"dia_id":"...","text_en":"..."}, ...]}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "session_translation",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "dia_id": {"type": "string"},
                                "text_en": {"type": "string"},
                            },
                            "required": ["dia_id", "text_en"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    }
    
    
def split_session_items(
    items: List[Dict[str, str]],
    max_items: int = MEAN_SESSION_LENGTH,
) -> List[List[Dict[str, str]]]:
    n = len(items)
    if n <= max_items:
        return [items]

    num_chunks = math.ceil(n / max_items)
    chunk_size = math.ceil(n / num_chunks)

    chunks: List[List[Dict[str, str]]] = []
    for i in range(0, n, chunk_size):
        chunks.append(items[i : i + chunk_size])

    return chunks


async def translate_qa_pair(
    client: AsyncOpenAI,
    model: str,
    question_ru: str,
    answer_ru: str,
) -> Dict[str, str]:
    """
    Translate one QA pair together.
    Uses strict JSON schema output.
    """
    system = (
        "You are a professional translator. Translate Russian to natural English.\n"
        "You are given a question–answer pair. Translate both together.\n"
        "Rules:\n"
        "- Preserve exact meaning and the relationship between question and answer.\n"
        "- Keep punctuation and sentence type where possible.\n"
        "- Preserve grammatical cues affecting meaning (gender, number, etc.).\n"
        "- Do not omit, generalize, or add information.\n"
        "- Keep names, titles, and quoted text consistent.\n"
        "- If the answer is an alphabetical list, reorder it to be correct in English while preserving the items.\n"
    )

    payload = {
        "question": question_ru,
        "answer": answer_ru,
    }

    async def _call():
        resp = await client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format=qa_response_schema(),
        )
        content = resp.choices[0].message.content
        obj = json.loads(content)
        return {
            "question_en": obj["question_en"],
            "answer_en": obj["answer_en"],
        }

    return await with_retries(_call)


async def translate_session(
    client: AsyncOpenAI,
    model: str,
    items_ru: List[Dict[str, str]],
) -> List[str]:
    system = (
        "You are a professional translator. Translate Russian to natural English.\n"
        "This is a conversation session; messages are context-dependent.\n"
        "Rules:\n"
        "- Preserve messages order and meaning exactly.\n"
        "- Preserve formatting inside each message text: keep newlines, markdown, bullets, code blocks, etc - if any.\n"
        "- Translate ONLY the message text; do not change dia_id.\n"
        "- Output must match the provided schema.\n"
    )
    payload = {"items": items_ru}

    async def _call():
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

        resp = await client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=messages,
            response_format=session_response_schema(),
        )

        content = resp.choices[0].message.content
        obj = json.loads(content)
        out_items = obj["items"]

        if len(out_items) != len(items_ru):
            if len(items_ru) > MEAN_SESSION_LENGTH:
                try:
                    chunks = split_session_items(items_ru)
                    translated = []

                    for chunk in chunks:
                        part = await translate_session(client, model, chunk)
                        if len(part) != len(chunk):
                            raise RuntimeError(
                                f"Chunk item count mismatch: {len(part)} != {len(chunk)}"
                            )
                        translated.extend(part)
                    return translated
                except Exception:
                    raise ValueError(
                            f"Session {items_ru[0]['dia_id']} item count mismatch: {len(out_items)} != {len(items_ru)}\n{items_ru}\n{content}"
                        )

        translated_texts: List[str] = []
        for in_item, out_item in zip(items_ru, out_items):
            if out_item["dia_id"] != in_item["dia_id"]:
                raise ValueError(
                    f"dia_id mismatch: {out_item['dia_id']} != {in_item['dia_id']}"
                )
            translated_texts.append(out_item["text_en"])

        return translated_texts

    return await with_retries(_call)


async def run_translation(
    data: Any,
    *,
    api_key: str,
    model: str,
    cache_path: str,
    concurrency: int,
    flush_every: int,
) -> Any:
    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON to be a list.")

    cache = SimpleJSONCache(cache_path)
    out_data = copy.deepcopy(data)

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "X-Title": "dataset-translation",
        },
    )

    qa_tasks: List[QATask] = []
    session_tasks: List[SessionTask] = []

    # 1) Собираем все задачи (без вызовов)
    for item_idx, item in enumerate(out_data):
        if not isinstance(item, dict):
            continue

        qa = item.get("qa")
        if isinstance(qa, list):
            for qa_idx, qa_item in enumerate(qa):
                if not isinstance(qa_item, dict):
                    continue

                question_ru = qa_item.get("question")
                answer_ru = qa_item.get("answer")

                if (
                    isinstance(question_ru, str) and question_ru.strip()
                    and isinstance(answer_ru, str) and answer_ru.strip()
                ):
                    ck = "qa_pair:" + sha1(
                        json.dumps(
                            {
                                "question": question_ru,
                                "answer": answer_ru,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
                    cached = cache.get(ck)
                    if (
                        isinstance(cached, dict)
                        and isinstance(cached.get("question_en"), str)
                        and isinstance(cached.get("answer_en"), str)
                    ):
                        continue

                    qa_tasks.append(
                        QATask(
                            item_idx=item_idx,
                            qa_idx=qa_idx,
                            question_ru=question_ru,
                            answer_ru=answer_ru,
                            cache_key=ck,
                        )
                    )

        conv = item.get("conversation")
        if isinstance(conv, dict):
            for sk in iter_session_keys(conv):
                sess = conv.get(sk)
                if not isinstance(sess, list) or not sess:
                    continue

                items_ru: List[Dict[str, str]] = []
                for m in sess:
                    if not isinstance(m, dict):
                        continue
                    t = m.get("text")
                    if not isinstance(t, str):
                        continue
                    items_ru.append(
                        {
                            "dia_id": str(m.get("dia_id", "")),
                            # "speaker": str(m.get("speaker", "")),
                            "text": t,
                        }
                    )

                if not items_ru:
                    continue

                ck = "session:" + sha1(json.dumps(items_ru, ensure_ascii=False))
                cached = cache.get(ck)
                if isinstance(cached, list) and all(isinstance(x, str) for x in cached):
                    continue

                session_tasks.append(
                    SessionTask(
                        item_idx=item_idx,
                        session_key=sk,
                        items_ru=items_ru,
                        cache_key=ck,
                    )
                )

    sem = asyncio.Semaphore(concurrency)
    completed = 0
    total = len(qa_tasks) + len(session_tasks)

    async def do_qa(t: QATask):
        nonlocal completed
        cached = cache.get(t.cache_key)
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("question_en"), str)
            and isinstance(cached.get("answer_en"), str)
        ):
            return

        async with sem:
            tr = await translate_qa_pair(client, model, t.question_ru, t.answer_ru)
            cache.set(t.cache_key, tr)
            completed += 1
            if completed % flush_every == 0:
                cache.flush()
            print(f"[progress] {completed}/{total} cached", file=sys.stderr)

    async def do_session(t: SessionTask):
        nonlocal completed
        cached = cache.get(t.cache_key)
        if isinstance(cached, list) and all(isinstance(x, str) for x in cached):
            return

        async with sem:
            trs = await translate_session(client, model, t.items_ru)
            cache.set(t.cache_key, trs)
            completed += 1
            if completed % flush_every == 0:
                cache.flush()
            print(f"[progress] {completed}/{total} cached", file=sys.stderr)

    # 2) Запускаем параллельно перевод
    # Важно: сессии и QA независимы → можно мешать в одну очередь.
    jobs = [do_qa(t) for t in qa_tasks] + [do_session(t) for t in session_tasks]
    if jobs:
        await asyncio.gather(*jobs)
    cache.flush()

    # 3) Применяем переводы в структуру датасета (строго по ключам)
    for item_idx, item in enumerate(out_data):
        if not isinstance(item, dict):
            continue

        qa = item.get("qa")
        if isinstance(qa, list):
            for qa_idx, qa_item in enumerate(qa):
                if not isinstance(qa_item, dict):
                    continue

                question_ru = qa_item.get("question")
                answer_ru = qa_item.get("answer")

                if (
                    isinstance(question_ru, str) and question_ru.strip()
                    and isinstance(answer_ru, str) and answer_ru.strip()
                ):
                    ck = "qa_pair:" + sha1(
                        json.dumps(
                            {
                                "question": question_ru,
                                "answer": answer_ru,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
                    tr = cache.get(ck)
                    if (
                        isinstance(tr, dict)
                        and isinstance(tr.get("question_en"), str)
                        and isinstance(tr.get("answer_en"), str)
                    ):
                        qa_item["question"] = tr["question_en"]
                        qa_item["answer"] = tr["answer_en"]

        conv = item.get("conversation")
        if isinstance(conv, dict):
            for sk in iter_session_keys(conv):
                sess = conv.get(sk)
                if not isinstance(sess, list) or not sess:
                    continue

                # Build same key again to pick cached translation
                items_ru: List[Dict[str, str]] = []
                idx_map: List[int] = []
                for i, m in enumerate(sess):
                    if not isinstance(m, dict):
                        continue
                    t = m.get("text")
                    if not isinstance(t, str):
                        continue
                    items_ru.append(
                        {
                            "dia_id": str(m.get("dia_id", "")),
                            "text": t,
                        }
                    )
                    idx_map.append(i)

                if not items_ru:
                    continue

                ck = "session:" + sha1(json.dumps(items_ru, ensure_ascii=False))
                trs = cache.get(ck)
                if isinstance(trs, list) and len(trs) == len(idx_map):
                    for j, sess_i in enumerate(idx_map):
                        sess[sess_i]["text"] = trs[j]

    return out_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input JSON path")
    ap.add_argument("--out", dest="out", required=True, help="Output JSON path")
    ap.add_argument(
        "--model",
        default="openai/gpt-4.1-mini",
        help="OpenRouter model id (default: openai/gpt-4o-mini)",
    )
    ap.add_argument("--cache", default="translation_cache.json", help="Cache file path")
    ap.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Max parallel requests (default: 16)",
    )
    ap.add_argument(
        "--flush-every",
        type=int,
        default=10,
        help="Flush cache every N completed tasks",
    )
    args = ap.parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY is not set", file=sys.stderr)
        sys.exit(2)

    with open(args.inp, "r", encoding="utf-8") as f:
        data = json.load(f)

    result = asyncio.run(
        run_translation(
            data,
            api_key=api_key,
            model=args.model,
            cache_path=args.cache,
            concurrency=max(1, args.concurrency),
            flush_every=max(1, args.flush_every),
        )
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Done. Wrote: {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()