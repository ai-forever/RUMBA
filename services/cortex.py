import time
from datetime import datetime
import chromadb
from typing import Any
from jinja2 import Template
from cortex.memory_system import AgenticMemorySystem
from cortex.constants import DEFAULT_STM_CAPACITY, DEFAULT_LLM_BACKEND, DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODEL
from evaluation.prompts import ANSWER_PROMPT_RU, ANSWER_PROMPT_EN
from .interface import MemoryService


class CortexService(MemoryService):

    is_async = False

    def __init__(self, embedder: str = DEFAULT_EMBEDDING_MODEL, top_k: int = 10):
        self.memory_system = AgenticMemorySystem(
            model_name=embedder,
            llm_backend=DEFAULT_LLM_BACKEND,
            llm_model=DEFAULT_LLM_MODEL,
            stm_capacity=DEFAULT_STM_CAPACITY,
            enable_smart_collections=True,
            enable_background_processing=False,
        )
        self.top_k = top_k

    def clear_user_collection(self, user_id: str) -> None:
        client = chromadb.PersistentClient(path="./chromadb_data")
        col_name = f"memories_{user_id}"
        if any(c.name == col_name for c in client.list_collections()):
            client.delete_collection(name=col_name)
            print(f"Deleted {user_id} collection")

    def add_one(self, user_id: str, payload: Any, timestamp: str) -> dict:
        proccessed_timestamp = CortexService.add_day_info_to_timestamp(timestamp)
        if isinstance(payload, list):
            payload = "\n".join([f"{m['role']}: {m['content']}" for m in payload])
        self.memory_system.add_note(content=payload, time=proccessed_timestamp, user_id=user_id)

        return {"status": "success"}

    def search(self, user_id: str, query: str, query_date=None, top_k: int = 10, max_retries=3, retry_delay=1, temporal_weight=None):
        retries = 0
            
        analyzed_query = self.memory_system.analyze_content(query)
        temporal_weight = 0.0  # Pure semantic search by default

        while retries < max_retries:
            try:
                # Search only in LTM as specified in requirements
                content_memories = self.memory_system.search_memory(
                    query=query,
                    user_id=user_id,
                    memory_source="ltm",  # Search only in LTM
                    limit=top_k // 2,
                    temporal_weight=temporal_weight
                )

                # If we have keywords from analysis, use them as an additional search
                keywords = analyzed_query.get("keywords", [])
                if keywords:
                    keyword_query = " ".join(keywords)
                    keyword_memories = self.memory_system.search_memory(
                        query=keyword_query,
                        user_id=user_id,  # Properly use the user_id
                        memory_source="ltm",
                        limit=top_k                    
                    )

                    # Combine and deduplicate results
                    combined_memories = content_memories.copy()
                    content_ids = {m["id"] for m in content_memories}
                    for memory in keyword_memories:
                        if memory["id"] not in content_ids:
                            combined_memories.append(memory)

                    # Trim if we have more than top_k combined results
                    memories = combined_memories[:top_k]
                else:
                    memories = content_memories

                break
            except Exception as e:
                print(f"Search error (attempt {retries + 1}): {e}")
                retries += 1
                if retries >= max_retries:
                    raise e
                time.sleep(retry_delay)

        # Format memories for response
        formatted_memories = []

        for memory in memories:
            memory_dict = {
                'memory': memory["content"],
                'timestamp': memory["timestamp"],
                'score': round(memory.get("score", 0.0), 2),
                'context': memory.get("context", ""),
                'keywords': memory.get("keywords", []),
                'tags': memory.get("tags", [])
            }
            formatted_memories.append(memory_dict)

        return formatted_memories

    def get_relevant_memories(self, user_id: str, message: str, query_date: datetime, lan: str) -> str:
        search_results = self.search(user_id, message, query_date, self.top_k)
        memories = CortexService.compose_search_context(search_results)

        prompt = ANSWER_PROMPT_RU if lan == "ru" else ANSWER_PROMPT_EN
        template = Template(prompt)
        return template.render(
            memories=memories,
            question=message,
            query_date=query_date,
            query_weekday=query_date.strftime('%A') if query_date else ""
        )

    @staticmethod
    def compose_search_context(memories):
        return [f"{item['timestamp']}: {item['memory']}" for item in memories]

    @staticmethod
    def add_day_info_to_timestamp(timestamp):
        day = CortexService.extract_day_from_timestamp(timestamp)
        day_info = f" ({day})" if day else ""
        final_timestamp = timestamp + day_info
        return final_timestamp

    @staticmethod
    def extract_day_from_timestamp(timestamp):
        if not isinstance(timestamp, str):
            return None

        try:
            if "(" in timestamp and ")" in timestamp:
                day_part = timestamp.split("(")[-1].split(")")[0].strip()
                if day_part:
                    return day_part

            try:
                from datetime import datetime
                parsed_dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                return parsed_dt.strftime("%A")
            except (ValueError, AttributeError):
                pass

            if "on" in timestamp:
                parts = timestamp.split("on")
                if len(parts) > 1:
                    date_part = parts[1].strip()
                    if "(" in date_part:
                        date_part = date_part.split("(")[0].strip()

                    from datetime import datetime
                    date_formats = [
                        "%d %B, %Y",
                        "%B %d, %Y",
                        "%d-%m-%Y",
                        "%Y-%m-%d",
                    ]

                    for fmt in date_formats:
                        try:
                            date_obj = datetime.strptime(date_part, fmt)
                            return date_obj.strftime("%A")
                        except ValueError:
                            continue

        except Exception as e:
            print(f"Could not parse timestamp: {timestamp} - {e}")

        return None