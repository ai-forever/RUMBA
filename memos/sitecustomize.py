from __future__ import annotations

from typing import Any
import logging

logger = logging.getLogger(__name__)

try:
    from memos.graph_dbs.neo4j_community import Neo4jCommunityGraphDB
    from memos.graph_dbs.neo4j import _flatten_info_fields, _prepare_node_metadata
    from memos.vec_dbs.base import VecDBItem
except Exception as e:
    logger.exception("Failed to import MemOS patch dependencies: %s", e)
else:

    def patched_add_nodes_batch(self, nodes: list[dict[str, Any]], user_name: str | None = None) -> None:
        print("neo4j_community add_nodes_batch:")
        if not nodes:
            logger.warning("[add_nodes_batch] Empty nodes list, skipping")
            return

        effective_user_name = user_name if user_name else self.config.user_name

        vec_items: list[VecDBItem] = []
        prepared_nodes: list[dict[str, Any]] = []

        for node_data in nodes:
            try:
                node_id = node_data.get("id")
                memory = node_data.get("memory")
                metadata = node_data.get("metadata", {})

                if node_id is None or memory is None:
                    logger.warning("[add_nodes_batch] Skip invalid node: missing id/memory")
                    continue

                if not self.config.use_multi_db and (self.config.user_name or effective_user_name):
                    metadata["user_name"] = effective_user_name

                metadata = _prepare_node_metadata(metadata)
                metadata = _flatten_info_fields(metadata)

                # Keep full metadata for non-Neo4j consumers
                full_metadata = metadata.copy()

                # Neo4j cannot store nested dicts as node properties
                neo4j_metadata = metadata.copy()
                for bad_key in ("scripts", "others"):
                    if bad_key in neo4j_metadata:
                        logger.warning(
                            "[add_nodes_batch] Dropping non-primitive metadata for Neo4j only: node=%s, key=%s",
                            node_id,
                            bad_key,
                        )
                        neo4j_metadata.pop(bad_key, None)

                full_metadata.setdefault("delete_time", "")
                full_metadata.setdefault("delete_record_id", "")
                neo4j_metadata.setdefault("delete_time", "")
                neo4j_metadata.setdefault("delete_record_id", "")

                embedding = full_metadata.pop("embedding", None)
                neo4j_metadata.pop("embedding", None)

                vector_sync_status = "success"
                vec_items.append(
                    VecDBItem(
                        id=node_id,
                        vector=embedding,
                        payload={
                            "memory": memory,
                            "vector_sync": vector_sync_status,
                            **full_metadata,
                        },
                    )
                )

                created_at = neo4j_metadata.pop("created_at")
                updated_at = neo4j_metadata.pop("updated_at")

                # keep parity in stored metadata
                full_metadata["vector_sync"] = vector_sync_status
                neo4j_metadata["vector_sync"] = vector_sync_status

                prepared_nodes.append(
                    {
                        "id": node_id,
                        "memory": memory,
                        "created_at": created_at,
                        "updated_at": updated_at,
                        "metadata": neo4j_metadata,
                    }
                )
            except Exception as e:
                logger.error(
                    f"[add_nodes_batch] Failed to prepare node {node_data.get('id', 'unknown')}: {e}",
                    exc_info=True,
                )
                continue

        if not prepared_nodes:
            logger.warning("[add_nodes_batch] No valid nodes to insert after preparation")
            return

        try:
            self.vec_db.add(vec_items)
        except Exception as e:
            logger.warning(f"[VecDB] batch insert failed: {e}")
            for node in prepared_nodes:
                node["metadata"]["vector_sync"] = "failed"

        query = """
            UNWIND $nodes AS node
            MERGE (n:Memory {id: node.id})
            SET n.memory = node.memory,
                n.created_at = datetime(node.created_at),
                n.updated_at = datetime(node.updated_at),
                n += node.metadata
        """

        nodes_data = [
            {
                "id": node["id"],
                "memory": node["memory"],
                "created_at": node["created_at"],
                "updated_at": node["updated_at"],
                "metadata": node["metadata"],
            }
            for node in prepared_nodes
        ]

        try:
            with self.driver.session(database=self.db_name) as session:
                session.run(query, nodes=nodes_data)
                logger.info(f"[add_nodes_batch] Successfully inserted {len(prepared_nodes)} nodes")
        except Exception as e:
            logger.error(f"[add_nodes_batch] Failed to add nodes: {e}", exc_info=True)
            raise

    Neo4jCommunityGraphDB.add_nodes_batch = patched_add_nodes_batch
    logger.warning("Applied external patch: Neo4jCommunityGraphDB.add_nodes_batch")