from typing import List, Dict, Optional, Any
from datetime import datetime

from rag.datastore import DataStore

class RagMemorySystem:    
    def __init__(self, model_name: str = "ai-forever/FRIDA"):
        
        self.model_name = model_name
        self.storage_path = f"./faiss_storage/{self.model_name.replace('/', '__')}"
    
        self.datastore = DataStore(
            embedder_model_name=self.model_name,
            storage_path=self.storage_path,
        )

    def add_note(self, content: str, time: str = None, user_id: Optional[str] = None):
        metadata = {
            "timestamp": time or datetime.now().isoformat(),
            "user_id": user_id,
        }
                
        try:
            self.datastore.add(
                message=content,
                user_id=user_id,
                metadata=metadata
            )   
        except Exception as e:
            print(f"Error adding note: {e}")

    def search_memory(self, query: str, limit: int = 10, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        try:
            search_results = self.datastore.search(
                query=query,
                user_id=user_id, 
                limit=limit
            )
            
            formatted_results = []
            for result in search_results["results"]:
                formatted_result = {
                    "content": result["memory"],
                    "timestamp": result.get("metadata", {}).get("timestamp", ""),
                    "score": result["score"],
                }
                formatted_results.append(formatted_result)
            
            return formatted_results
            
        except Exception as e:
            print(f"Error searching memory: {e}")
            return []

    def clear_user_collection(self, user_id: str) -> None:
        try:
            result = self.datastore.delete_all(user_id=user_id)
            print(f"Cleared collection for user {user_id}: {result}")
        except Exception as e:
            print(f"Error clearing user collection: {e}")
