from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, List
from datetime import datetime

class MemoryService(ABC):
    is_async: bool = False

    @abstractmethod
    def clear_user_collection(self, user_id: str) -> None:
        """
        Clears all user memories
        """
        pass

    @abstractmethod
    def add_one(self, user_id: str, payload: Any, timestamp: str) -> dict:
        """
        Adds 1 user memory
        Returns {"status": "success"} 
        """
        pass


    @abstractmethod
    def get_relevant_memories(self, user_id: str, message: str, query_date: datetime, lan: str) -> str:
        """
        Searches relevant user memories based on a message (query) and question date. Returns filled prompt template for an answer containing formatted memories.
        """
        pass


