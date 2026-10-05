"""
name:
MemoryBench QA (RUMBA)

abstract:
Custom QA benchmark for evaluating memory frameworks. Each row is a single QA sample.

languages:
english

tags:
qa, memory, rag
"""
from pathlib import Path
from aenum import extend_enum

from lighteval.metrics.metrics_sample import JudgeLLM
from lighteval.models.model_output import ModelResponse
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.utils.metric_utils import SampleLevelMetric

from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod

from evaluation.prompts import JUDGE_CRITERIA_EN, JUDGE_CRITERIA_NAME_EN, JUDGE_PROMPT_EN

import numpy as np
import re
import json

LOG_PATH = "evaluation/results/judge_logs_en_deepseek_full.jsonl"


def memorybench_prompt(line: dict, task_name: str = None) -> Doc:
    """
    Expected dataset columns (train split):
      - question: str
      - answer: str
      - (optional) id, conversation_idx, user_id, category, evidence, question_date
    """
    return Doc(
        id=line['id'],
        task_name=task_name,
        query=line['question'],
        choices=[line["answer"]],
        gold_index=0,
        specific={
            "user_id": line['user_id'], 
            "question_date": line["question_date"],
            "category": line["category"],
            "evidence": line["evidence"],
            "conversation": line["conversation"]
        }
    )


def judge_template(question: str, answer: str, gold: str | None = None, options=None) -> str:
    prompt = JUDGE_PROMPT_EN.format(instruction=question,
                                reference_answer=gold,
                                answer=answer,
                                criteria_name=JUDGE_CRITERIA_NAME_EN,
                                criteria_rubrics=JUDGE_CRITERIA_EN)
    return [{"role": "user", "content": prompt}]


def extract_judge_feedback(jsonresp):
    print(jsonresp)
    if isinstance(jsonresp, list):
        jsonresp = jsonresp[0]

    raw_response = "" if jsonresp is None else str(jsonresp)
    text = raw_response.strip()

    candidates = []

    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        candidates.append(match.group(1))

    if text:
        candidates.append(text)

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        candidates.append(text[start:end + 1])

    seen = set()
    unique_candidates = []
    for candidate in candidates:
        candidate = candidate.strip()
        if candidate and candidate not in seen:
            unique_candidates.append(candidate)
            seen.add(candidate)

    for candidate in unique_candidates:
        try:
            verdict = json.loads(candidate)
            label = verdict["verdict"]
            reasoning = verdict["reasoning"]

            if isinstance(label, str) and label.strip().isdigit():
                label = int(label.strip())

            if label in [0, 1, 2, 3]:
                return reasoning, label, raw_response, True
        except Exception:
            pass

        verdict_match = re.search(r'"verdict"\s*:\s*([0-3])', candidate)
        if not verdict_match:
            verdict_match = re.search(r"\bverdict\b\s*[:=]\s*([0-3])", candidate, re.IGNORECASE)

        if verdict_match:
            label = int(verdict_match.group(1))

            reasoning_match = re.search(r'"reasoning"\s*:\s*"((?:[^"\\]|\\.)*)"', candidate, re.DOTALL)
            if reasoning_match:
                reasoning = reasoning_match.group(1)
                try:
                    reasoning = json.loads(f'"{reasoning}"')
                except Exception:
                    pass
            else:
                reasoning = ""

            return reasoning, label, raw_response, True

    return "Failed to parse judge response", 0, raw_response, False


def process_judge_response(response) -> int:
    _, label, _, parse_ok = extract_judge_feedback(response)
    
    if not parse_ok:
        return 0
    
    if label in [0, 1]:
        return 0
    elif label in [2, 3]:
        return 1
    return 0


class JudgeLLMRUMBA(JudgeLLM):
    available_models_openai = ["deepseek/deepseek-r1"]
    def __init__(self):
        super().__init__(
            judge_model_name="deepseek/deepseek-r1",
            template=judge_template,
            process_judge_response=process_judge_response,
            judge_backend="openai",
            url='https://openrouter.ai/api/v1',
            short_judge_name="rumba-judge",
            max_tokens=4096,
        )

    def compute(self, doc: Doc, model_response: ModelResponse) -> bool:
        response = model_response.text[0]
        question_date = doc.specific['question_date']
        q_with_date = f"{doc.query} (current date: {question_date.date()})"

        result = None
        raw_judge_response = ""

        for attempt in range(1, 4):
            try:
                score, _, judge_response = self.judge.evaluate_answer(
                    question=q_with_date,
                    answer=response,
                    gold=doc.choices[doc.gold_index]
                )
            except Exception as e:
                judge_reason = f"judge.evaluate_answer failed: {type(e).__name__}: {e}"

                if attempt == 3:
                    result = {
                        "score": 0,
                        "judge_reason": judge_reason,
                        "judge_vertict": 0,
                        "raw_judge_response": raw_judge_response,
                        "parse_ok": False,
                        "attempt": attempt,
                    }
                    break

                continue

            judge_reason, judge_vertict, raw_judge_response, parse_ok = extract_judge_feedback(judge_response)

            if parse_ok:
                result = {
                    "score": score,
                    "judge_reason": judge_reason,
                    "judge_vertict": judge_vertict,
                    "raw_judge_response": raw_judge_response,
                    "parse_ok": True,
                    "attempt": attempt,
                }
                break

            if attempt == 3:
                result = {
                    "score": 0,
                    "judge_reason": "Failed to parse judge response after 3 attempts",
                    "judge_vertict": 0,
                    "raw_judge_response": raw_judge_response,
                    "parse_ok": False,
                    "attempt": attempt,
                }

        print(f"Q: {q_with_date} | G: {doc.choices[doc.gold_index]} | A: {response} | BV: {result['score']} | R: {result['judge_reason']}")
        
        record = {
            "question": doc.query,
            "gold": doc.choices[doc.gold_index],
            "answer": response,
            "verdict": result["judge_vertict"],
            "binary_verdict": result["score"],
            "judge_reason": result["judge_reason"],
            "judge_raw_response": result["raw_judge_response"],
            "judge_parse_ok": result["parse_ok"],
            "judge_attempt": result["attempt"],
            "category": doc.specific['category']
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return result["score"]


rumba_metric = SampleLevelMetric(
    metric_name="llm-judge-accuracy",
    higher_is_better=True,
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=JudgeLLMRUMBA(),
    corpus_level_fn=np.mean,
)

extend_enum(Metrics, "rumba_metric", rumba_metric)

memorybench_qa = LightevalTaskConfig(
    name="rumba",
    prompt_function=memorybench_prompt,
    hf_repo=str(Path(__file__).resolve().parents[2] / "data" / "review_hf"),
    hf_subset="en",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    metrics=[Metrics.f1_score, Metrics.rumba_metric],
    stop_sequence=["\n"],
    version=0
)

TASKS_TABLE = [memorybench_qa]