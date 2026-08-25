import sys
from backend.engines.graph_engine import generate_graph_scenario
from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality

vectors = [v for v in load_vector_configs() if v.modality == Modality.GRAPH]
print(f"Loaded {len(vectors)} graph vectors")

budget = {v.vector_id: 100 for v in vectors}
try:
    txn_df, node_df, graphs = generate_graph_scenario(vectors, budget_map=budget)
    print(f"Generated {len(txn_df)} txns")
except Exception as e:
    import traceback
    traceback.print_exc()
