import os
import re
import chromadb

from typing import List, Tuple
from dotenv import load_dotenv

load_dotenv()

PREFIX = os.getenv("CHROMA_PREFIX", "memories_user_")

def connect_chroma():
    host = os.getenv("CHROMA_HOST", "localhost")
    port = int(os.getenv("CHROMA_PORT", "8000"))
    if host:
        return chromadb.HttpClient(host=host, port=port)
    return chromadb.Client()

def extract_user_index(name: str) -> int:
    m = re.match(rf"^{re.escape(PREFIX)}(\d+)$", name)
    return int(m.group(1)) if m else 10**9

def list_collection_names(client) -> List[str]:
    items = client.list_collections()
    names = []
    for it in items:
        if hasattr(it, "name"):
            names.append(it.name)
        else:
            names.append(it.get("name"))
    return names

def get_count(coll) -> int:
    if hasattr(coll, "count"):
        return coll.count()
    batch = coll.get(ids=[], include=[])
    raise RuntimeError("Collection.count() недоступен в клиенте/сервере Chroma.")

def main():
    client = connect_chroma()
    all_names = list_collection_names(client)

    target_names = [n for n in all_names if re.match(rf"^{re.escape(PREFIX)}\d+$", n)]
    if not target_names:
        print(f"Не нашёл коллекции с префиксом '{PREFIX}'.")
        return

    rows: List[Tuple[str, int, int]] = []
    for name in target_names:
        coll = client.get_collection(name=name)
        cnt = get_count(coll)
        rows.append((name, extract_user_index(name), cnt))

    rows.sort(key=lambda x: x[1])

    print("Количество элементов по пользователям (из коллекций Chroma):")
    for name, idx, cnt in rows:
        print(f"{name} (user_{idx}): {cnt}")

if __name__ == "__main__":
    main()
