import argparse, json, time, traceback, asyncio, os, inspect
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from services.memos import MemOSService
from services.mem0 import Mem0Service
from services.rag import RagService
from services.fullcontext import FullContextService
from tqdm import tqdm

from dotenv import load_dotenv
load_dotenv()

MAX_WORKERS_CAP = 100


def conversation_to_payload(item, idx):
    """
    Единая логика: для каждого user-сообщения сформировать
    (user_id, message="<user>: <text>", timestamp, sample_id)
    """
    conv = item["conversation"]
    a, b = conv["speaker_a"], conv["speaker_b"]
    user = a if "user" in a.lower() else b
    user_id = f"{user}_{idx}"
    sample_id = item.get("sample_id", str(idx))

    def _gen():
        for key, chats in conv.items():
            if key in ["speaker_a", "speaker_b"] or "date" in key or "timestamp" in key:
                continue
            timestamp = conv.get(f"{key}_date_time", "")
            for m in (chats or []):
                if m.get("speaker") == user:
                    message = f"{user}: {m.get('text','')}"
                    yield (user_id, message, timestamp)

    return user_id, _gen(), sample_id


def conversation_to_pairs(item, idx):
    """
    Единая логика: для каждого user-сообщения сформировать
    (user_id,
     pair = [{'role': 'user', 'content': '...'},
             {'role': 'assistant', 'content': '...'}],
     timestamp,
     sample_id)
    """
    conv = item["conversation"]
    a, b = conv["speaker_a"], conv["speaker_b"]

    user = a if "user" in a.lower() else b
    assistant = b if user == a else a

    user_id = f"{user}_{idx}"
    sample_id = item.get("sample_id", str(idx))

    def _gen():
        for key, chats in conv.items():
            if key in ["speaker_a", "speaker_b"] or "date" in key or "timestamp" in key:
                continue

            timestamp = conv.get(f"{key}_date_time", "")
            chats = chats or []

            raw_pairs = []
            for i in range(0, len(chats) - 1, 2):
                raw_pairs.append((chats[i], chats[i + 1]))

            if len(chats) % 2 == 1:
                last_msg = chats[-1]
                if last_msg.get("speaker") != user:
                    raise ValueError(
                        f"Unexpected last speaker (not user) in odd-length dialog: key={key}, idx={idx}"
                    )

                fake_assistant = {
                    "speaker": assistant,
                    "text": "",
                }
                raw_pairs.append((last_msg, fake_assistant))

            for first, second in raw_pairs:
                if first.get("speaker") != user or second.get("speaker") != assistant:
                    raise ValueError(
                        f"Unexpected speaker order in conversation: key={key}, idx={idx}, "
                        f"first={first.get('speaker')}, second={second.get('speaker')}"
                    )

                pair = [
                    {"role": "user", "content": first.get("text", "")},
                    {"role": "assistant", "content": second.get("text", "")},
                ]

                yield (user_id, pair, timestamp)

    return user_id, _gen(), sample_id


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_add_stats(records):
    by_sample = {}
    for r in records:
        by_sample.setdefault(r["sample_id"], []).append(r["add_time"])
    out = {}
    for sid, v in by_sample.items():
        v_sorted = sorted(v)
        n = len(v_sorted)
        p50 = v_sorted[int(0.5 * (n - 1))] if n else 0.0
        p95 = v_sorted[int(0.95 * (n - 1))] if n else 0.0
        out[sid] = {
            "count": n,
            "total": sum(v_sorted) if n else 0.0,
            "avg": (sum(v_sorted) / n) if n else 0.0,
            "p50": p50,
            "p95": p95,
        }
    return out


def make_service(args):
    if args.technique_type == "mem0":
        return Mem0Service(is_graph=args.graph, top_k=args.top_k)
    if args.technique_type == "zep":
        from services.zep import ZepService
        return ZepService(top_k=args.top_k, embedder=args.embedder_model)
    if args.technique_type == "cortex":
        from services.cortex import CortexService
        return CortexService(top_k=args.top_k, embedder=args.embedder_model)
    if args.technique_type == "memos":
        return MemOSService(top_k=args.top_k)
    if args.technique_type == "rag":
        return RagService(embedder=args.embedder_model, top_k=args.top_k)
    if args.technique_type == "fullcontext":
        return FullContextService(args.answer_model)
    raise ValueError("unknown service type")


# ====== ADD ======

def run_add_sync(service, data, max_workers, semantic_segments):
    records = []

    conv_jobs = []
    total_msgs = 0
    for idx, item in enumerate(data):
        try:
            if semantic_segments:
                user_id, batches_iter, sample_id = conversation_to_pairs(item, idx)
            else:  
                user_id, batches_iter, sample_id = conversation_to_payload(item, idx)
            
            service.clear_user_collection(user_id)

            batches = list(batches_iter)
            total_msgs += len(batches)
            conv_jobs.append((user_id, batches, sample_id))
        except Exception as e:
            tqdm.write(f"Error in idx={idx}: {e}")
            continue

    def _process_conversation(job):
        user_id, batches, sample_id = job
        out = []

        for (uid, payload, ts) in batches:
            res = None
            for attempt in range(3):
                try:
                    t1 = time.time()
                    service.add_one(user_id, payload, ts)
                    dt = time.time() - t1
                    res = {"sample_id": sample_id, "user_id": user_id, "add_time": dt}
                    break
                except Exception as e:
                    if attempt < 2:
                        time.sleep(1)
                    else:
                        tqdm.write(f"add_one sync failed for {uid}_#{sample_id} after 3 attempts: {e}")
            if res:
                out.append(res)
        return out, len(batches)

    with ThreadPoolExecutor(max_workers=min(max_workers, MAX_WORKERS_CAP)) as pool:
        futs = [pool.submit(_process_conversation, job) for job in conv_jobs]
        with tqdm(total=total_msgs, desc="Adding memories sync", unit="msg") as pbar:
            for fut in as_completed(futs):
                try:
                    recs, n_msgs = fut.result()
                    records.extend(recs)
                    pbar.update(n_msgs)
                except Exception as e:
                    tqdm.write(f"Error in worker: {e}")
                    pbar.update(0)

    return records


async def run_add_async(service, data, max_workers, semantic_segments=False):
    records = []
    sem = asyncio.Semaphore(min(max_workers, MAX_WORKERS_CAP))

    conv_jobs = []
    total_msgs = 0
    for idx, item in enumerate(data):
        try:
            if semantic_segments:
                user_id, batches_iter, sample_id = conversation_to_pairs(item, idx)
            else:  
                user_id, batches_iter, sample_id = conversation_to_payload(item, idx)
            await service.clear_user_collection(user_id)

            batches = list(batches_iter)
            total_msgs += len(batches)
            conv_jobs.append((user_id, batches, sample_id))
        except Exception:
            traceback.print_exc()
            continue

    pbar = tqdm(total=total_msgs, desc="Adding memories async", unit="msg")

    async def _process_conversation(job, semantic_segments=False):
        _, batches, sample_id = job
        try:
            async with sem:
                for i, (uid, payload, ts) in enumerate(batches):
                    t_start = time.time()
                    ok = False
                    is_final = i == len(batches) - 1
                    for attempt in range(3):
                        try:
                            await service.add_one(uid, payload, ts)
                            ok = True
                            break
                        except Exception as e:
                            if attempt < 2:
                                await asyncio.sleep(1)
                            else:
                                traceback.print_exc()
                                tqdm.write(f"add_one async failed for {uid}_#{sample_id} after 3 attempts: {e}")
                    if ok:
                        dt = time.time() - t_start
                        records.append({"sample_id": sample_id, "user_id": uid, "add_time": dt})
                    pbar.update(1)
        except Exception:
            traceback.print_exc()

    tasks = [asyncio.create_task(_process_conversation(job, semantic_segments)) for job in conv_jobs]
    if tasks:
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            pbar.close()

    return records


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--technique_type", required=True, choices=["mem0", "zep", "cortex", "memos", "rag"], help="Memory framework to run")
    ap.add_argument("--method", type=str, default="add", choices=["add"], help="Pipeline stage (currently only ingestion)")
    ap.add_argument("--data", required=True, help="Path to input ru / en dataset (JSON)")
    ap.add_argument("--output_folder", required=True, help="Directory to save output statistics")
    ap.add_argument("--graph", action="store_true", help="Enable graph mode (for mem0 only)")
    ap.add_argument("--semantic", action="store_true", help="Use user–assistant pairs instead of plain text")
    ap.add_argument("--workers", type=int, default=5, help="Number of parallel workers")
    ap.add_argument("--top_k", type=int, default=10, help="Number of memories retrieved per query")
    ap.add_argument("--embedder_model", type=str, default="ai-forever/FRIDA", help="Embedding model for local frameworks")

    
    args = ap.parse_args()

    Path(args.output_folder).mkdir(parents=True, exist_ok=True)

    service = make_service(args)
    data = load_data(args.data)

    if args.method == "add":
        stats_json = os.path.join(
            args.output_folder,
            f"{args.technique_type}_{args.method}_stats.json"
        )
        if args.graph:
            stats_json = os.path.join(
                args.output_folder,
                f"{args.technique_type}_{args.method}_graph_True_stats.json"
            )
        if getattr(service, "is_async", False):
            records = asyncio.run(run_add_async(service, data, args.workers, args.semantic))
        else:
            records = run_add_sync(service, data, args.workers, args.semantic)

        stats = aggregate_add_stats(records)
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
