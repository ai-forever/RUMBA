import os
import aiohttp
import asyncio
import json
from typing import Any, List, Dict, Optional
from datetime import datetime
from dotenv import load_dotenv
from jinja2 import Template
from .interface import MemoryService
from neo4j import AsyncGraphDatabase
from qdrant_client import AsyncQdrantClient, models
from evaluation.prompts import ANSWER_PROMPT_RU, ANSWER_PROMPT_EN
from services.utils import add_day_info_to_timestamp

load_dotenv()


class MemOSService(MemoryService):
    is_async = True
    
    def __init__(
        self, 
        base_url: str = "http://localhost:8000",
        vllm_url: Optional[str] = None,
        top_k: int = 10,
        default_interests: str = "General",
        memory_type: str = "text_mem"
    ):
        self.base_url = base_url
        self.vllm_url = vllm_url or os.getenv("VLLM_API_BASE") or "http://localhost:8083/v1"
        self.top_k = top_k
        self.default_interests = default_interests
        self.memory_type = memory_type
        self.session = None
        self.vllm_session = None
        
        self._registered_users: set[str] = set()
        self._user_register_locks: dict[str, asyncio.Lock] = {}
        self.qdrant_client = AsyncQdrantClient(url=f"http://{os.getenv('QDRANT_HOST')}:{os.getenv('QDRANT_PORT')}")
        
    async def _ensure_session(self):
        if self.session is None:
            self.session = aiohttp.ClientSession()
            
    async def _ensure_vllm_session(self):
        if self.vllm_session is None:
            self.vllm_session = aiohttp.ClientSession()
            
    async def _make_request(
        self,
        method: str,
        endpoint: str,
        data: Optional[Dict] = None,
        timeout_total: int = 30,
    ) -> Dict:
        await self._ensure_session()
        url = f"{self.base_url}{endpoint}"

        try:
            async with self.session.request(
                method=method,
                url=url,
                json=data,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=timeout_total)
            ) as response:
                text = await response.text()

                if not (200 <= response.status < 300):
                    raise Exception(f"MemOS API error: {response.status}, body={text}")

                if not text.strip():
                    return {}

                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    print(f"[MemOS] Non-JSON response from {endpoint}: {text[:500]}")
                    return {"raw_text": text}

        except asyncio.TimeoutError:
            print(f"[MemOS] TIMEOUT {method} {endpoint}; payload={data}")
            raise Exception(f"MemOS timeout on {method} {endpoint}")

        except Exception as e:
            print(f"[MemOS] ERROR {method} {endpoint}: {type(e).__name__}: {repr(e)}")
            raise

    async def _call_vllm(self, messages: List[Dict[str, str]]) -> str:
        await self._ensure_vllm_session()

        payload = {
            "model": os.getenv("MOS_CHAT_MODEL", "openai/gpt-4o-mini"),
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0.1
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"
        }

        try:
            async with self.vllm_session.post(
                f"{self.vllm_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=60)
            ) as response:
                text = await response.text()

                if response.status != 200:
                    raise Exception(f"vLLM API error: {response.status}, {text}")

                result = json.loads(text)
                return result["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Error calling vLLM: {e}")
            raise
    
    async def _ensure_user_registered(self, user_id: str, mem_cube_id: Optional[str] = None) -> str:
        if mem_cube_id is None:
            mem_cube_id = user_id

        if user_id in self._registered_users:
            return mem_cube_id

        lock = self._user_register_locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            self._user_register_locks[user_id] = lock

        async with lock:
            if user_id in self._registered_users:
                return mem_cube_id

            try:
                await self._make_request("GET", f"/product/users/{user_id}")
            except Exception as e:
                if "404" not in str(e) and "not found" not in str(e).lower():
                    raise

                await self._make_request(
                    "POST",
                    "/product/users/register",
                    {
                        "user_id": user_id,
                        "mem_cube_id": mem_cube_id,
                        "user_name": user_id,
                        "interests": self.default_interests
                    }
                )

                await self._make_request("GET", f"/product/users/{user_id}")

            self._registered_users.add(user_id)
            return mem_cube_id
    
    async def clear_user_collection(self, user_id: str) -> None:
        try:
            neo4j_driver = AsyncGraphDatabase.driver(os.getenv("MEMOS_NEO4J_URI"), auth=(os.getenv("MEMOS_NEO4J_USER"), os.getenv("MEMOS_NEO4J_PASSWORD")))
            async with neo4j_driver.session() as session:
                result = await session.run(
                    """
                    MATCH (n)
                    WHERE n.user_id = $user_id OR n.user_name = $user_id
                    DETACH DELETE n
                    """,
                    user_id=user_id,
                )
                await result.consume()


            await self.qdrant_client.delete(
                collection_name=os.getenv("QDRANT_MEMOS_TEST_COLLECTION_NAME"),
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="user_id",
                                match=models.MatchValue(value=user_id),
                            ),
                        ],
                    )
                ),
            )
            print(f"Deleted user {user_id} collections")
        finally:
            neo4j_driver.close()

    async def add_one(self, user_id: str, payload: Any, timestamp: str) -> dict:
        mem_cube_id = await self._ensure_user_registered(user_id)
        
        if isinstance(payload, list):
            for message in payload:
                message["chat_time"] = timestamp
        try:
            await self._make_request(
                "POST",
                "/product/add",
                {
                    "user_id": user_id,
                    "messages": payload,
                    "mem_cube_id": mem_cube_id,
                },
                timeout_total=200
            )
            return {"status": "success"}
        except Exception as e:
            print(f"Error adding memory for user {user_id}: {e}")
            return {"status": "failed", "error": str(e)}
    
    async def search(
        self, 
        user_id: str, 
        query: str, 
        query_date: Optional[datetime] = None,
        max_retries: int = 3,
        retry_delay: int = 10
    ) -> list:
        mem_cube_id = await self._ensure_user_registered(user_id)
        retries = 0
        while retries < max_retries:
            try:
                search_data = {
                    "user_id": user_id,
                    "query": query,
                    "mem_cube_id": mem_cube_id,
                    "top_k": self.top_k,
                }                
                
                response = await self._make_request(
                    "POST",
                    "/product/search",
                    search_data
                )           
                
                
                semantic_memories = []
                if not response:
                    raise ValueError("Empty response from /product/search")
                if response.get("code", 0) == 200:
                    data = response.get("data") or {}
                    text_mem_blocks = data.get("text_mem") or []

                    if isinstance(text_mem_blocks, list) and len(text_mem_blocks) > 0:
                        first_block = text_mem_blocks[0] or {}
                        memories = first_block.get("memories") or []

                        if isinstance(memories, list):
                            for item in memories:
                                # use real timestamp from dataset sessions
                                metadata = await self.qdrant_client.retrieve(
                                    collection_name=os.getenv("QDRANT_MEMOS_TEST_COLLECTION_NAME"),
                                    ids=[item.get("id")],
                                    with_payload=True,
                                    with_vectors=False,
                                )
                                timestamp = ""
                                try:
                                    source_chat = metadata[0].payload.get("sources", [])
                                    timestamp = json.loads(source_chat[0])["chat_time"]
                                except Exception as e:
                                    print(e)
                                    pass
                                memory_dict = {
                                    "memory": item.get("memory", ""),
                                    "timestamp": timestamp
                                }
                                semantic_memories.append(memory_dict)
                
                for memory in semantic_memories:
                    if memory["timestamp"]:
                        memory["timestamp_with_day"] = add_day_info_to_timestamp(memory["timestamp"])
                    else:
                        memory["timestamp_with_day"] = ""
                
                return semantic_memories
                
            except Exception as e:
                retries += 1
                print(f"Search error (attempt {retries}/{max_retries}): {e}")
                if retries >= max_retries:
                    raise e
                await asyncio.sleep(retry_delay)
        
        return []

    
    async def get_relevant_memories(
        self, 
        user_id: str, 
        message: str, 
        query_date: datetime, 
        lan: str
    ) -> str:
        semantic_memories = await self.search(user_id, message, query_date)
        
        formatted_memories = []
        for item in semantic_memories:
            timestamp = item.get("timestamp_with_day", item.get("timestamp", ""))
            if timestamp:
                formatted_memories.append(f"{timestamp}: {item['memory']}")
            else:
                formatted_memories.append(item['memory'])
        
        prompt = ANSWER_PROMPT_RU if lan == "ru" else ANSWER_PROMPT_EN
        template = Template(prompt)
        return template.render(
            memories=formatted_memories,
            question=message,
            query_date=query_date,
            query_weekday=query_date.strftime('%A') if query_date else ""
        )
    
    @property
    def memory_system(self):
        return self
    
    @property
    def llm(self):
        class LLMInterface:
            def __init__(self, service):
                self.service = service
            
            async def generate_response(self, messages):
                return await self.service._call_vllm(messages)
        
        return LLMInterface(self)
    
    @property 
    def llm_client(self):
        class LLMClientInterface:
            def __init__(self, service):
                self.service = service
            
            async def _create_completion(self, messages):
                return await self.service._call_vllm(messages)
        
        return LLMClientInterface(self)
