## Running MemOS server


## 1. Install & run databases
- `neo4j-community 5.26.0` (default port 7687)
- `qdrant 1.14.0` (default port 6333)

## 2. Run Embedder server
Choose & run embedder based on language
- for ru subset evaluation:
```
make run-frida
```
- for en subset evaluation:
```
make run-qwen
```


## 3. Run MemOS
Fill in `memos/MemOS/.env` with variables below. Fill in openai your API credentials. Use appropriate embedder configuration!
`EMBEDDING_DIMENSION=1536`, `MOS_EMBEDDER_MODEL=ai-forever/FRIDA` for Russiang /  `EMBEDDING_DIMENSION=1024`, `MOS_EMBEDDER_MODEL=Qwen/Qwen3-Embedding-0.6B` for English.


```bash
TZ=Asia/Shanghai

MOS_CUBE_PATH=/tmp/data_test
MEMOS_BASE_PATH=.
MOS_ENABLE_DEFAULT_CUBE_CONFIG=true
MOS_ENABLE_REORGANIZE=false
MOS_TEXT_MEM_TYPE=general_text
ASYNC_MODE=sync

MOS_TOP_K=50
NEO4J_BACKEND=neo4j-community
INCLUDE_EMBEDDING=true
ENABLE_CHAT_API=true

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

QDRANT_HOST=localhost
QDRANT_PORT=6333

MOS_CHAT_MODEL_PROVIDER=openai
MOS_CHAT_MODEL=openai/gpt-4o-mini
MOS_CHAT_TEMPERATURE=0.8
MOS_MAX_TOKENS=2048
MOS_TOP_P=0.9

OPENAI_API_KEY=sk-...
OPENAI_API_BASE=https://openrouter.ai/api/v1
OPENAI_BASE_URL=https://openrouter.ai/api/v1

VLLM_API_BASE=https://openrouter.ai/api/v1

MEM_READER_BACKEND=multimodal_struct
MEMRADER_MODEL=openai/gpt-4o-mini
MEMRADER_API_BASE=https://openrouter.ai/api/v1
MEMRADER_API_KEY=sk-...
MEMRADER_MAX_TOKENS=4000

EMBEDDING_DIMENSION=1536
# EMBEDDING_DIMENSION=1024
MOS_EMBEDDER_BACKEND=universal_api
MOS_EMBEDDER_PROVIDER=openai
MOS_EMBEDDER_MODEL=ai-forever/FRIDA
# MOS_EMBEDDER_MODEL=Qwen/Qwen3-Embedding-0.6B
MOS_EMBEDDER_API_BASE=http://localhost:8001/v1
MOS_EMBEDDER_API_KEY=EMPTY

MOS_RERANKER_BACKEND=cosine_local
CHAT_MODEL_LIST=[{"backend":"openai","support_models":["openai/gpt-4o-mini"],"model_name_or_path":"openai/gpt-4o-mini","api_key":"sk-...","api_base":"https://openrouter.ai/api/v1","temperature":0.8,"max_tokens":2048,"top_p":0.9,"top_k":50,"remove_think_prefix":true}]
```

Then run server:
```
make run-memos-server
```
**Warning: before running server for evaluation in different language, manualle delete `neo4j_vec_db` Qdrant collection.**
E.g., using `curl -X DELETE 'http://localhost:6333/collections/neo4j_vec_db'`

Alternatively, you can manually change hardcoded collection name in `MemOS/src/memos/api/config.py:680` before running server.