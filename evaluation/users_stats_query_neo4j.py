import os
from collections import defaultdict
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()


URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "newpassword"))

Q_NODES_BY_LABEL = """
MATCH (n)
WHERE n.group_id IS NOT NULL
WITH n.group_id AS gid, labels(n) AS ls
UNWIND ls AS label
RETURN gid, label, count(*) AS cnt
ORDER BY toInteger(split(gid, '_')[1]) ASC, label ASC
"""

Q_RELS_BY_TYPE_NODE_OWNED = """
MATCH (n)-[r]-()
WHERE n.group_id IS NOT NULL
RETURN n.group_id AS gid, type(r) AS rel_type, count(*) AS cnt
ORDER BY toInteger(split(gid, '_')[1]) ASC, rel_type ASC
"""

def run(query):
    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        driver.verify_connectivity()
        with driver.session() as session:
            return [dict(r) for r in session.run(query)]

def print_section(title, rows, key_field, kind_field, cnt_field):
    print(f"\n=== {title} ===")
    grouped = defaultdict(lambda: defaultdict(int))
    for r in rows:
        grouped[r[key_field]][r[kind_field]] += r[cnt_field]

    def gid_key(g):
        try:
            return int(g.split("_", 1)[1])
        except Exception:
            return 10**9

    for gid in sorted(grouped.keys(), key=gid_key):
        print(f"\n{gid}:")
        for k, v in sorted(grouped[gid].items()):
            print(f"  {k}: {v}")

if __name__ == "__main__":
    node_rows = run(Q_NODES_BY_LABEL)
    rel_rows = run(Q_RELS_BY_TYPE_NODE_OWNED)

    print_section("Nodes by label", node_rows, "gid", "label", "cnt")
    print_section("Relationships by type", rel_rows, "gid", "rel_type", "cnt")
