import yaml
with open('backend/config/vectors.yaml') as f:
    data = yaml.safe_load(f)

for v in data['vectors']:
    if v.get('modality') == 'graph':
        print(f"Vector {v['vector_id']}:")
        for k, val in v['generation_params'].items():
            print(f"  {k}: {val}")
