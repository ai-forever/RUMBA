import os
import time
import json
from typing import Any, List
from jinja2 import Template
from datetime import datetime
from dotenv import load_dotenv

from rag.memory_system import RagMemorySystem
from evaluation.prompts import ANSWER_PROMPT_RU, ANSWER_PROMPT_EN
from services.utils import add_day_info_to_timestamp

load_dotenv()


class RagService:
    is_async = False

    def __init__(self, embedder: str, top_k: int = 10):
        self.model_name = embedder
        self.memory_system = RagMemorySystem(model_name=self.model_name)
        self.top_k = top_k

    def clear_user_collection(self, user_id: str) -> None:
        self.memory_system.clear_user_collection(user_id)
    
    def add_one(self, user_id: str, payload: Any, timestamp: str) -> dict:
        if isinstance(payload, list):
            payload = "\n".join(
                f"{msg['role']}: {msg['content']}"
                for msg in payload
            )

        self.memory_system.add_note(
            content=payload,
            user_id=user_id,
            time=timestamp
        )
        return {"status": "success"}
        
    def search(self, user_id: str, query: str, top_k: int = 10, max_retries=3, 
               retry_delay=1):
        retries = 0
        
        while retries < max_retries:
            try:
                memories = self.memory_system.search_memory(
                    query=query,
                    user_id=user_id,
                    limit=top_k
                )
                break
            except Exception as e:
                print(f"Search error (attempt {retries + 1}): {e}")
                retries += 1
                if retries >= max_retries:
                    raise e
                time.sleep(retry_delay)

        return memories
    
    def get_relevant_memories(self, user_id: str, message: str, query_date: datetime, lan: str) -> str:
        search_results = self.search(user_id, message, self.top_k)
        formatted_memories = []
        for search_res in search_results:
            memory = search_res["content"]
            ts = search_res["timestamp"]
            ts_with_weekday = add_day_info_to_timestamp(ts)
            formatted_memories.append(f"{ts_with_weekday}: {memory}")
        
        prompt = ANSWER_PROMPT_RU if lan == "ru" else ANSWER_PROMPT_EN
        template = Template(prompt)
        return template.render(
            memories=formatted_memories,
            question=message,
            query_date=query_date,
            query_weekday=query_date.strftime('%A') if query_date else ""
        )