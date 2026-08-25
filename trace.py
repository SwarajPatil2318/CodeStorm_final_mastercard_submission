import sys
from backend.engines.text_engine import generate_fraud_text
from backend.schemas.models import VectorConfig

config = VectorConfig(
    vector_id="vec_123",
    name="Test Vector",
    category="email",
    base_probability=0.1,
    velocity_multiplier=1.0,
    amount_multiplier=1.0,
    time_distribution={"start": 0, "end": 24},
    description="test"
)

res = generate_fraud_text(config, 2)
for r in res:
    print(r)
