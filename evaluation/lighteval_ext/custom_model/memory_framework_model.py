from __future__ import annotations

import os
from typing import List
from tqdm import tqdm

from openai import OpenAI, AsyncOpenAI
from lighteval.models.abstract_model import LightevalModel
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.utils.cache_management import SampleCache

from evaluation.run_experiments_add import make_service
from concurrent.futures import ThreadPoolExecutor, as_completed
import asyncio
import time


class _NoTokenizer:
    def encode(self, text: str, **kwargs):
        return text.split()

    def decode(self, tokens, **kwargs):
        if isinstance(tokens, (list, tuple)):
            return " ".join(map(str, tokens))
        return str(tokens)


class MemoryFrameworkModel(LightevalModel):
    """
    Custom model for lighteval 0.13.0:
    - generation is delegated to underlying Memory Service (service.get_relevant_memories + internal LLM)
    - implements required abstract members expected by your lighteval build
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # caching
        self._cache = SampleCache(config)
        # required abstract props
        self._tokenizer = _NoTokenizer()
        self._max_length = None
        self._add_special_tokens = False

        args = self.create_args()
        self.service = make_service(args)
        self.is_async = self.service.is_async
        self.technique_type = args.technique_type

        self.openai_client = OpenAI()
        self.openai_client_async = AsyncOpenAI()
        self.answer_model = args.answer_model
        self.answer_language = os.environ.get("ANSWER_LAN")
        self.max_workers_cap = args.workers_cap

        # generation params
        self.gen_temperature = 0.0
        self.gen_top_p = 1.0
        self.gen_seed = 42
        self.gen_max_tokens = 384 # ~ 1.3x length of longest answer
        self.gen_max_retries = 5

    # ---- required abstract properties ----

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def add_special_tokens(self) -> bool:
        return self._add_special_tokens

    # ---- required methods ----

    def greedy_until(self, docs: List[Doc]):
        out: list[ModelResponse | None] = [None] * len(docs)

        # =====================
        # SYNC service branch
        # =====================
        if not getattr(self.service, "is_async", False):
            client = self.openai_client

            def _process_one(i: int, doc: Doc):
                print(doc.query)
                spec = doc.specific or {}
                user_id = spec.get("user_id")
                qd = spec.get("question_date")

                qa_prompt = self.service.get_relevant_memories(
                    user_id=user_id,
                    message=doc.query,
                    query_date=qd,
                    lan=self.answer_language,
                )
                print(qa_prompt)

                resp = self.answer_question_sync(client, qa_prompt, self.answer_model)
                txt = resp.choices[0].message.content or ""
                return i, ModelResponse(text=[txt], text_post_processed=[txt])

            with ThreadPoolExecutor(max_workers=self.max_workers_cap) as pool:
                futs = [pool.submit(_process_one, i, doc) for i, doc in enumerate(docs)]
                with tqdm(total=len(docs), desc="Generating answers (sync)", unit="q") as pbar:
                    for fut in as_completed(futs):
                        i, mr = fut.result()
                        out[i] = mr
                        pbar.update(1)

            non_empty_results = [x for x in out if x is not None]
            assert len(out) == len(docs) == len(non_empty_results)
            return out

        # =====================
        # ASYNC service branch
        # =====================
        async def _run_async():
            client = self.openai_client_async
            sem = asyncio.Semaphore(self.max_workers_cap)

            async def _process_one(i: int, doc: Doc):
                async with sem:
                    print(doc.query)
                    spec = doc.specific or {}
                    user_id = spec.get("user_id")
                    qd = spec.get("question_date")
                    conversation = spec.get("conversation")
                    
                    qa_prompt = ""
                    if self.technique_type == "fullcontext":
                        qa_prompt = self.service.get_all_memories(
                            message=doc.query,
                            query_date=qd,
                            lan=self.answer_language,
                            conversation=conversation
                        )
                    else:
                        qa_prompt = await self.service.get_relevant_memories(
                            user_id=user_id,
                            message=doc.query,
                            query_date=qd,
                            lan=self.answer_language,
                        )
                        print(qa_prompt)
                    resp = await self.answer_question_async(client, qa_prompt, self.answer_model)
                    txt = resp.choices[0].message.content or ""
                    return i, ModelResponse(text=[txt], text_post_processed=[txt])

            tasks = [asyncio.create_task(_process_one(i, doc)) for i, doc in enumerate(docs)]

            with tqdm(total=len(docs), desc="Generating answers (async)", unit="q") as pbar:
                for coro in asyncio.as_completed(tasks):
                    i, mr = await coro
                    out[i] = mr
                    pbar.update(1)

            non_empty_results = [x for x in out if x is not None]
            assert len(out) == len(docs) == len(non_empty_results)
            return out

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_run_async())
        else:
            return _run_async()

    def loglikelihood(self, docs: List[Doc]) -> List[ModelResponse]:
        return NotImplementedError

    def loglikelihood_rolling(self, docs: List[Doc]) -> List[ModelResponse]:
        return NotImplementedError
    
    # ---- extra methods ----
    @staticmethod
    def create_args():
        technique_type = os.environ.get("MB_TECHNIQUE_TYPE")
        top_k = int(os.environ.get("MB_TOP_K"))
        graph = True if os.environ.get("MB_GRAPH") == "1" else False
        workers_cap = int(os.environ.get("MAX_WORKERS_CAP"))
        answer_model = os.environ.get("MB_ANSWER_MODEL")
        rag_embedder_model = os.environ.get("RAG_EMBEDDER_MODEL")
        
        class _Args:
            pass

        args = _Args()
        args.technique_type = technique_type
        args.top_k = top_k
        args.graph = graph
        args.answer_model = answer_model
        args.workers_cap = workers_cap
        args.embedder_model = rag_embedder_model
        
        return args

    def answer_question_sync(self, client, qa_prompt, model, max_retries=None):
        max_retries = max_retries or self.gen_max_retries

        last_error = None
        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": qa_prompt}],
                    temperature=self.gen_temperature,
                    top_p=self.gen_top_p,
                    seed=self.gen_seed,
                    max_tokens=self.gen_max_tokens,
                )
                if resp is None or not resp.choices:
                    raise ValueError("Empty response from model")
                return resp
            except Exception as e:
                last_error = e
                if attempt == max_retries - 1:
                    raise e
                time.sleep(2 ** attempt)

        raise last_error

    async def answer_question_async(self, client, qa_prompt, model, max_retries=None):
        max_retries = max_retries or self.gen_max_retries

        last_error = None
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": qa_prompt}],
                    temperature=self.gen_temperature,
                    top_p=self.gen_top_p,
                    seed=self.gen_seed,
                    max_tokens=self.gen_max_tokens,
                )
                if resp is None or not resp.choices:
                    raise ValueError("Empty response from model")
                return resp
            except Exception as e:
                print(e)
                last_error = e
                if attempt == max_retries - 1:
                    raise e
                await asyncio.sleep(2 ** attempt)

        raise last_error