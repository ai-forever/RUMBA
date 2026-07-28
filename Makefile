# Evaluation MemOS
run-memos-add-ru:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type memos --method add --data evaluation/data/data_locomo_format.json --output_folder evaluation/results/ --workers 10 --semantic

run-memos-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type memos --output_folder evaluation/results/lighteval_out --top_k 10 --lan ru --workers 10

run-memos-add-en:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type memos --method add --data evaluation/data/data_locomo_format_en.json --output_folder evaluation/results/ --workers 10 --semantic

run-memos-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type memos --output_folder evaluation/results/lighteval_out --top_k 10 --lan en --workers 10

# Evaluation mem0
run-mem0-add-ru:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type mem0 --method add --data evaluation/data/data_locomo_format.json --output_folder evaluation/results/ --workers 5 --semantic

run-mem0-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type mem0 --output_folder evaluation/results/lighteval_out --top_k 10 --lan ru

run-mem0-add-en:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type mem0 --method add --data evaluation/data/data_locomo_format_en.json --output_folder evaluation/results/ --workers 5 --semantic

run-mem0-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type mem0 --output_folder evaluation/results/lighteval_out --top_k 10 --lan en

# Evaluation mem0g
run-mem0g-add-ru:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type mem0 --method add --data evaluation/data/data_locomo_format.json --output_folder evaluation/results/ --workers 5 --semantic --graph

run-mem0g-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type mem0 --output_folder evaluation/results/lighteval_out --top_k 10 --lan ru --graph

run-mem0g-add-en:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type mem0 --method add --data evaluation/data/data_locomo_format_en.json --output_folder evaluation/results/ --workers 5 --semantic --graph

run-mem0g-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type mem0 --output_folder evaluation/results/lighteval_out --top_k 10 --lan en --graph


# Evaluation full context
run-gpt-4.1-mini-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 10 --answer_model openai/gpt-4.1-mini

run-gemini-3.1-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 10 --answer_model google/gemini-3.1-flash-lite-preview

run-llama-4-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 10 --answer_model meta-llama/llama-4-maverick

run-minimax-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 10 --answer_model minimax/minimax-01

run-grok-4.1-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 10 --answer_model x-ai/grok-4.1-fast

run-gpt-5.4-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 1 --answer_model openai/gpt-5.4

run-claude-sonnet-4.6-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan ru --workers 1 --answer_model anthropic/claude-sonnet-4.6

run-gpt-4.1-mini-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 10 --answer_model openai/gpt-4.1-mini

run-gemini-3.1-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 10 --answer_model google/gemini-3.1-flash-lite-preview

run-llama-4-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 10 --answer_model meta-llama/llama-4-maverick

run-minimax-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 10 --answer_model minimax/minimax-01

run-grok-4.1-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 10 --answer_model x-ai/grok-4.1-fast

run-gpt-5.4-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 1 --answer_model openai/gpt-5.4

run-claude-sonnet-4.6-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type fullcontext --output_folder evaluation/results/lighteval_out --lan en --workers 1 --answer_model anthropic/claude-sonnet-4.6

# Evaluation zep
run-zep-add-ru:
	PYTHONPATH=.:./graphiti python evaluation/run_experiments_add.py --technique_type zep --method add --data evaluation/data/data_locomo_format.json --output_folder evaluation/results/ --workers 10 --semantic

run-zep-lighteval-ru:
	PYTHONPATH=.:./graphiti python evaluation/run_lighteval.py --technique_type zep --output_folder evaluation/results/lighteval_out --top_k 10 --lan ru --workers 1

run-zep-add-en:
	PYTHONPATH=.:./graphiti python evaluation/run_experiments_add.py --technique_type zep --method add --data evaluation/data/data_locomo_format_en.json --output_folder evaluation/results/ --workers 10 --embedder_model Qwen/Qwen3-Embedding-0.6B --semantic

run-zep-lighteval-en:
	PYTHONPATH=.:./graphiti python evaluation/run_lighteval.py --technique_type zep --output_folder evaluation/results/lighteval_out --top_k 10 --lan en --workers 1 --embedder_model Qwen/Qwen3-Embedding-0.6B


# Evaluation cortex
run-chromadb:
	chroma run --host localhost --port 8003 --path ./chromadb_data

run-cortex-add-ru:
	PYTHONPATH=.:./cortex python evaluation/run_experiments_add.py --technique_type cortex --method add --data evaluation/data/data_locomo_format.json --output_folder evaluation/results/ --workers 5 --semantic

run-cortex-lighteval-ru:
	PYTHONPATH=.:./cortex python evaluation/run_lighteval.py --technique_type cortex --output_folder evaluation/results/lighteval_out --top_k 10 --lan ru --workers 10

run-cortex-add-en:
	PYTHONPATH=.:./cortex python evaluation/run_experiments_add.py --technique_type cortex --method add --data evaluation/data/data_locomo_format_en.json --output_folder evaluation/results/ --workers 5 --embedder_model Qwen/Qwen3-Embedding-0.6B --semantic

run-cortex-lighteval-en:
	PYTHONPATH=.:./cortex python evaluation/run_lighteval.py --technique_type cortex --output_folder evaluation/results/lighteval_out --top_k 10 --lan en --workers 10 --embedder_model Qwen/Qwen3-Embedding-0.6B


# Evaluation RAG
run-rag-add-ru:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type rag --method add --data evaluation/data/data_locomo_format.json --output_folder evaluation/results/ --workers 10 --embedder_model ai-forever/FRIDA --semantic

run-rag-lighteval-ru:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type rag --output_folder evaluation/results/lighteval_out --top_k 10 --lan ru --workers 10 --embedder_model ai-forever/FRIDA

run-rag-add-en:
	PYTHONPATH=. python evaluation/run_experiments_add.py --technique_type rag --method add --data evaluation/data/data_locomo_format_en.json --output_folder evaluation/results/ --workers 10 --embedder_model Qwen/Qwen3-Embedding-0.6B --semantic

run-rag-lighteval-en:
	PYTHONPATH=. python evaluation/run_lighteval.py --technique_type rag --output_folder evaluation/results/lighteval_out --top_k 10 --lan en --workers 10 --embedder_model Qwen/Qwen3-Embedding-0.6B

