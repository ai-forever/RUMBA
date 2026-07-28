from __future__ import annotations

import os, asyncio
from datetime import datetime
from typing import Any, Union
from dotenv import load_dotenv
from graphiti.graphiti_core import Graphiti
from graphiti.graphiti_core.utils.maintenance.graph_data_operations import clear_data
from graphiti.graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF, EDGE_HYBRID_SEARCH_RRF
from .interface import MemoryService
from evaluation.prompts import ANSWER_PROMPT_RU, ANSWER_PROMPT_EN
from jinja2 import Template
from services.utils import TIMESTAMP_FORMAT
from graphiti_core.embedder import EmbedderClient

from collections.abc import Iterable
from sentence_transformers import SentenceTransformer

load_dotenv()

class ZepService(MemoryService):
    is_async = True

    def __init__(self, embedder: str, top_k: int = 10):
        uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        user = os.environ.get("NEO4J_USER", "neo4j")
        pwd = os.environ.get("NEO4J_PASSWORD", "password")
        self.memory_system = Graphiti(
            uri, user, pwd, embedder=ZepHFEmbedderClient(embedder)
        )
        self.top_k = top_k

    async def clear_user_collection(self, user_id: str) -> None:
        await clear_data(self.memory_system.driver, [user_id])
        await self.memory_system.build_indices_and_constraints()
        print(f'Deleted {user_id} collection')

    async def add_one(self, user_id: str, payload: Any, timestamp: str) -> dict:
        if isinstance(payload, list):
            payload = "\n".join([f"{m['role']}: {m['content']}" for m in payload])
        
        await self.memory_system.add_episode(
            name="User message",
            episode_body=payload,
            source_description="chat",
            reference_time=datetime.strptime(timestamp, TIMESTAMP_FORMAT),
            group_id=user_id
        )
        return {"status": "success"}
        
    async def get_relevant_memories(self, user_id, message, query_date: datetime, lan: str) -> str:
        search_results = await asyncio.gather(
            self.memory_system._search(query=message, group_ids=[user_id], config=NODE_HYBRID_SEARCH_RRF),
            self.memory_system._search(query=message, group_ids=[user_id], config=EDGE_HYBRID_SEARCH_RRF)
        )
        nodes = search_results[0].nodes
        edges = search_results[1].edges
        
        memories = ZepService.compose_search_context(edges, nodes)
        prompt = ANSWER_PROMPT_RU if lan == "ru" else ANSWER_PROMPT_EN
        template = Template(prompt)

        return template.render(
            memories=memories,
            question=message,
            query_date=query_date,
            query_weekday=query_date.strftime("%A") if query_date else "",
        )

    @staticmethod
    def compose_search_context(edges, nodes):
        memories = []
        for edge in edges:
            dt = edge.valid_at
            ts_w_weekdat = dt.strftime("%Y-%m-%d %H:%M:%S (%A)") if dt else "????-??-?? ??:??:?? (?)"
            info = f"{ts_w_weekdat}: {edge.fact}"
            memories.append(info)
        return memories


class ZepHFEmbedderClient(EmbedderClient):
    def __init__(self, model_name: str, device: str | None = None):
        self.model = SentenceTransformer(model_name, device=device)

    async def create(self, input_data: Union[str, list[str], Iterable[int], Iterable[Iterable[int]]]) -> list[float]:
        if isinstance(input_data, str):
            embeddings = await asyncio.to_thread(
                self.model.encode,
                [input_data],
                normalize_embeddings=True,
            )
            return embeddings[0].tolist()

        if isinstance(input_data, list) and all(isinstance(x, str) for x in input_data):
            embeddings = await asyncio.to_thread(
                self.model.encode,
                input_data,
                normalize_embeddings=True,
            )
            return embeddings[0].tolist()

        raise ValueError("Unsupported input type for create")

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        embeddings = await asyncio.to_thread(
            self.model.encode,
            input_data_list,
            normalize_embeddings=True,
        )
        return [emb.tolist() for emb in embeddings]