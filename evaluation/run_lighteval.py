from __future__ import annotations

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.custom.custom_model import CustomModelConfig
from lighteval.pipeline import Pipeline, PipelineParameters, ParallelismManager
from evaluation.metric_analytics import load_details_df, build_cat_stats, save_cat_json, append_summary_rows

load_dotenv()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--technique_type", default='cortex', choices=["mem0", "zep", "cortex", "memos", "rag", "fullcontext"], help="Memory framework to evaluate")
    ap.add_argument("--output_folder", default='evaluation/results/lighteval_out', help="Directory to store evaluation outputs and logs")
    ap.add_argument("--top_k", type=int, default=10, help="Number of memories retrieved per query")
    ap.add_argument("--graph", action="store_true", help="Enable graph mode (for mem0 only)")
    ap.add_argument("--max_samples", type=int, default=0, help="Limit number of evaluated samples (0 = use full dataset)")
    ap.add_argument("--workers", type=int, default=10, help="Number of parallel workers")
    ap.add_argument("--lan", default='ru', choices=["ru", "en"], help="Language of the dataset and evaluation pipeline")
    ap.add_argument("--answer_model", default='openai/gpt-4.1-mini', help="LLM used for answer generation")
    ap.add_argument("--embedder_model", default='ai-forever/FRIDA', help="Embedding model for local frameworks")

    
    args = ap.parse_args()

    out_dir = Path(args.output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    # env for custom model
    os.environ["MB_TECHNIQUE_TYPE"] = args.technique_type
    os.environ["MB_TOP_K"] = str(args.top_k)
    os.environ["MB_GRAPH"] = "1" if args.graph else "0"
    os.environ["ANSWER_LAN"] = args.lan
    os.environ["MAX_WORKERS_CAP"] = str(args.workers)
    os.environ["MB_ANSWER_MODEL"] = args.answer_model
    if args.technique_type in ["rag", "zep", "cortex", "memos"]:
        os.environ["RAG_EMBEDDER_MODEL"] = args.embedder_model
    

    # create and run lighteval pipeline
    custom_tasks_dir = Path(__file__).parent / "lighteval_ext" / "custom_tasks" / f"rumba_{args.lan}.py"

    model_file = Path(__file__).parent / "lighteval_ext" / "custom_model" / "memory_framework_model.py"

    model_name = f"{args.answer_model}_fc" if args.technique_type == "fullcontext" else args.technique_type
    model_cfg = CustomModelConfig(
        model_name=model_name,
        model_definition_file_path=str(model_file),
    )

    pipeline_params = PipelineParameters(
        launcher_type=ParallelismManager.OPENAI,
        custom_tasks_directory=str(custom_tasks_dir),
        dataset_loading_processes=1,
        max_samples=(args.max_samples if args.max_samples > 0 else None),
    )

    evaluation_tracker = EvaluationTracker(
        output_dir=args.output_folder,
        save_details=True,
        push_to_hub=False,
        push_to_tensorboard=False,
    )

    pipeline = Pipeline(
        tasks="rumba",
        pipeline_parameters=pipeline_params,
        evaluation_tracker=evaluation_tracker,
        model_config=model_cfg,
    )
    pipeline.evaluate()
    pipeline.save_and_push_results()

    # calculate & save scores distribution
    df = load_details_df(args.output_folder, model_name)
    stats = build_cat_stats(df)

    stats_with_summary = append_summary_rows(stats)
    print(stats_with_summary.to_string(index=False))

    out_json = save_cat_json(stats_with_summary, args.output_folder, model_name, f"category_avg_score_{args.lan}.json")
    print(f"Saved category stats json to: {out_json}")

if __name__ == "__main__":
    main()
