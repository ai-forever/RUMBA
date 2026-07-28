import faiss
import numpy as np
import json
import re
import os
from typing import List, Dict, Any, Union
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document
import torch

class DataStore:
    def __init__(self, embedder_model_name: str, storage_path: str = "./faiss_storage"):
        self.storage_path = storage_path
        self.embedder = self._initialize_embedder(embedder_model_name)
        self.embedding_dim = self._get_embedding_dim()
        
        os.makedirs(self.storage_path, exist_ok=True)
        
        self.user_indices = {}  # user_id -> faiss_index
        self.user_documents = {}  # user_id -> list[Document]
        self.user_metadata = {}  # user_id -> list[metadata]
        
        self._load_all_indices()
    
    @staticmethod
    def _initialize_embedder(model_name):        
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

    @staticmethod
    def _safe_user_id(user_id: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(user_id))
        if not safe:
            raise ValueError("Invalid user_id")
        return safe

    
    def _get_embedding_dim(self):
        test_embedding = self.embedder.embed_query("test")
        return len(test_embedding)
    
    def _get_index_path(self, user_id: str) -> str:
        safe_user_id = self._safe_user_id(user_id)
        return os.path.join(self.storage_path, f"{safe_user_id}.index")
    
    def _get_data_path(self, user_id: str) -> str:
        safe_user_id = self._safe_user_id(user_id)
        return os.path.join(self.storage_path, f"{safe_user_id}_data.json")
    

    def _save_index(self, user_id: str):
        if user_id in self.user_indices:
            index_path = self._get_index_path(user_id)
            faiss.write_index(self.user_indices[user_id], index_path)

            data_path = self._get_data_path(user_id)
            data = {
                "documents": [
                    {
                        "page_content": doc.page_content,
                        "metadata": doc.metadata,
                    }
                    for doc in self.user_documents.get(user_id, [])
                ],
                "metadata": self.user_metadata.get(user_id, []),
            }

            with open(data_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)

    

    def _load_index(self, user_id: str) -> bool:
        index_path = self._get_index_path(user_id)
        data_path = self._get_data_path(user_id)

        if os.path.exists(index_path) and os.path.exists(data_path):
            try:
                index = faiss.read_index(index_path)
                self.user_indices[user_id] = index

                with open(data_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                documents = []
                for item in data.get("documents", []):
                    documents.append(
                        Document(
                            page_content=item.get("page_content", ""),
                            metadata=item.get("metadata", {}),
                        )
                    )

                self.user_documents[user_id] = documents
                self.user_metadata[user_id] = data.get("metadata", [])

                return True
            except Exception as e:
                print(f"Error loading index for user {user_id}: {e}")
                return False

        return False

    
    def _load_all_indices(self):
        if not os.path.exists(self.storage_path):
            return

        for filename in os.listdir(self.storage_path):
            if filename.endswith(".index"):
                user_id = filename[:-len(".index")]
                self._load_index(user_id)

    
    def add(self, message: Union[str, List[Dict]], user_id: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        if isinstance(message, list):
            return self._add_batch(message, user_id, metadata)
        else:
            return self._add_single(message, user_id, metadata)
    
    def _add_single(self, message: str, user_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        doc = Document(page_content=message, metadata=metadata or {})
        
        embedding = self.embedder.embed_query(message)
        embedding_array = np.array([embedding], dtype=np.float32)
        
        if user_id not in self.user_indices:
            index = faiss.IndexFlatIP(self.embedding_dim)
            self.user_indices[user_id] = index
            self.user_documents[user_id] = []
            self.user_metadata[user_id] = []
        
        self.user_indices[user_id].add(embedding_array)
        self.user_documents[user_id].append(doc)
        self.user_metadata[user_id].append(metadata or {})
        self._save_index(user_id)
        return {"status": "success", "message": "Memory added successfully"}
    
    def _add_batch(self, messages: List[Dict], user_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        contents = []
        for msg in messages:
            if isinstance(msg, dict) and 'content' in msg:
                contents.append(msg['content'])
            else:
                contents.append(str(msg))
        
        embeddings = self.embedder.embed_documents(contents)
        embedding_array = np.array(embeddings, dtype=np.float32)
        
        if user_id not in self.user_indices:
            index = faiss.IndexFlatIP(self.embedding_dim)
            self.user_indices[user_id] = index
            self.user_documents[user_id] = []
            self.user_metadata[user_id] = []
        
        self.user_indices[user_id].add(embedding_array)
        
        for i, content in enumerate(contents):
            doc_metadata = metadata.copy() if metadata else {}
            if i < len(messages) and isinstance(messages[i], dict) and 'role' in messages[i]:
                doc_metadata['role'] = messages[i]['role']
            
            doc = Document(page_content=content, metadata=doc_metadata)
            self.user_documents[user_id].append(doc)
            self.user_metadata[user_id].append(doc_metadata)
        
        self._save_index(user_id)
        return {"status": "success", "message": f"Added {len(messages)} memories"}
    
    def search(self, query: str, user_id: str, limit: int = 10) -> Dict[str, Any]:
        if user_id not in self.user_indices:
            if not self._load_index(user_id):
                return {"results": []}
        
        query_embedding = self.embedder.embed_query(query)
        query_array = np.array([query_embedding], dtype=np.float32)
        
        index = self.user_indices[user_id]
        scores, indices = index.search(query_array, min(limit, index.ntotal))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.user_documents[user_id]):
                doc = self.user_documents[user_id][idx]
                metadata = self.user_metadata[user_id][idx]
                
                results.append({
                    "memory": doc.page_content,
                    "metadata": metadata,
                    "score": float(score)
                })
        return {"results": results}
    
    def delete_all(self, user_id: str) -> Dict[str, Any]:
        if user_id in self.user_indices:
            del self.user_indices[user_id]
            del self.user_documents[user_id]
            del self.user_metadata[user_id]
        
        index_path = self._get_index_path(user_id)
        data_path = self._get_data_path(user_id)
        
        if os.path.exists(index_path):
            os.remove(index_path)
        if os.path.exists(data_path):
            os.remove(data_path)
        return {"status": "success", "message": f"Deleted all data for user {user_id}"}
