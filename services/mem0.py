import os, time
from typing import Any, Optional, List
from datetime import datetime
from dotenv import load_dotenv
from mem0 import MemoryClient
from jinja2 import Template
from .interface import MemoryService
from evaluation.prompts import ANSWER_PROMPT_RU, ANSWER_PROMPT_EN

load_dotenv()

custom_instructions = """
Generate personal memories that follow these guidelines:

1. Each memory should be self-contained with complete context, including:
   - The person's name, do not use "user" while creating memories
   - Personal details (career aspirations, hobbies, life circumstances)
   - Emotional states and reactions
   - Ongoing journeys or future plans
   - Specific dates when events occurred

2. Include meaningful personal narratives focusing on:
   - Identity and self-acceptance journeys
   - Family planning and parenting
   - Creative outlets and hobbies
   - Mental health and self-care activities
   - Career aspirations and education goals
   - Important life events and milestones

3. Make each memory rich with specific details rather than general statements
   - Include timeframes (exact dates when possible)
   - Name specific activities (e.g., "charity race for mental health" rather than just "exercise")
   - Include emotional context and personal growth elements

4. Extract memories only from user messages, not incorporating assistant responses

5. Format each memory as a paragraph with a clear narrative structure that captures the person's experience, challenges, and aspirations

6. Memory should be in the same language as the original text.
"""

class Mem0Service(MemoryService):
    is_async = False

    def __init__(self, config: Optional[dict] = None, is_graph: Optional[bool] = False, top_k=10):
        self.is_graph = is_graph
        self.top_k = top_k
        self.config = config
        self.mem0_client = MemoryClient(
            api_key=os.getenv("MEM0_API_KEY"),
            org_id=os.getenv("MEM0_ORGANIZATION_ID"),
            project_id=os.getenv("MEM0_PROJECT_ID"),
        )
        self.filter_memories = False

        self.mem0_client.update_project(custom_instructions=custom_instructions)
    
    def clear_user_collection(self, user_id: str) -> None:
        pass
        # res = self.mem0_client.delete_all(user_id=user_id)
        # print(res['message'])
        # print(f'Deleted {user_id} collection')

    def add_memory(self, user_id, messages, metadata, retries=3):
        for attempt in range(retries):
            try:
                res = self.mem0_client.add(
                    messages, user_id=user_id, version="v2", metadata=metadata, enable_graph=self.is_graph
                )
                print(res)
                return
            except Exception as e:
                if attempt < retries - 1:
                    time.sleep(1)  # Wait before retrying
                    continue
                else:
                    raise e
    def add_one(self, user_id: str, payload: Any, timestamp: str) -> dict:
        self.add_memory(messages=payload, user_id=user_id, metadata={"timestamp": timestamp})
        return {"status": "success"}

    def search_memory(self, user_id, query, max_retries=3, retry_delay=1):
        retries = 0
        memories = []
        while retries < max_retries:
            try:
                if self.is_graph:
                    memories = self.mem0_client.search(
                        query,
                        user_id=user_id,
                        top_k=self.top_k,
                        filter_memories=self.filter_memories,
                        enable_graph=True,
                        output_format="v1.1",
                    )
                else:
                    memories = self.mem0_client.search(
                        query, user_id=user_id, top_k=self.top_k, filter_memories=self.filter_memories
                    )
                break
            except Exception as e:
                print("Retrying...")
                retries += 1
                if retries >= max_retries:
                    raise e
                time.sleep(retry_delay)

        if not self.is_graph:
            semantic_memories = [
                {
                    "memory": memory["memory"],
                    "timestamp": memory["metadata"]["timestamp"],
                    "score": round(memory["score"], 2),
                }
                for memory in memories
            ]
            return semantic_memories
        else:
            # no timestamps in graph memories are returned
            graph_memories = [{
                "memory": {"source": relation["source"], "relationship": relation["relationship"], "target": relation["target"]}
                } for relation in memories["relations"]
            ]
            return graph_memories

    def get_relevant_memories(self, user_id: str, message: str, query_date: datetime, lan: str) -> str:
        search_results = self.search_memory(user_id, message)
        memories = Mem0Service.compose_search_context(search_results, self.is_graph)

        prompt = ANSWER_PROMPT_RU if lan == "ru" else ANSWER_PROMPT_EN
        template = Template(prompt)
        return template.render(
            memories=memories,
            question=message,
            query_date=query_date,
            query_weekday=query_date.strftime('%A') if query_date else ""
        )

    @staticmethod
    def compose_search_context(memories, graph=False):
        if graph:
            return [f"{item['memory']}" for item in memories]
    
        formatted_memories = [f"{item['timestamp']} ({datetime.fromisoformat(item['timestamp']).strftime('%A')}): {item['memory']}" for item in memories]
        return formatted_memories

