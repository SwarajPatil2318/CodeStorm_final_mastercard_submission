import yaml

with open('backend/config/vectors.yaml', 'r') as f:
    data = yaml.safe_load(f)

profiles = {
    'IL-001': 'high_value',
    'CNP-004': 'elevated',
    'RT-002': 'elevated',
    'B2B-004': 'high_value',
    'CR-001': 'elevated',
    'CR-003': 'high_value',
    'CR-004': 'suppressed',
    'FI-002': 'normal',
    'FI-004': 'elevated'
}

for v in data['vectors']:
    if v['modality'] == 'graph':
        vid = v['vector_id']
        if vid in profiles:
            v['generation_params']['amount_profile'] = profiles[vid]

class IndentDumper(yaml.Dumper):
    def increase_indent(self, flow=False, indentless=False):
        return super(IndentDumper, self).increase_indent(flow, False)

with open('backend/config/vectors.yaml', 'w') as f:
    yaml.dump(data, f, Dumper=IndentDumper, default_flow_style=False, sort_keys=False)
