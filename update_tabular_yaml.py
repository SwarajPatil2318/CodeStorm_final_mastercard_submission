import yaml

with open('backend/config/vectors.yaml', 'r') as f:
    data = yaml.safe_load(f)

profiles = {
    'IL-002': 'high_value',
    'DF-003': 'high_value',
    'CP-001': 'elevated',
    'CP-003': 'normal',
    'CP-004': 'normal',
    'CNP-001': 'suppressed',
    'CNP-002': 'normal',
    'CNP-003': 'elevated',
    'RT-001': 'high_value',
    'RT-003': 'elevated',
    'RT-004': 'high_value',
    'B2B-001': 'high_value',
    'CR-002': 'high_value',
    'MA-001': 'normal',
    'MA-004': 'normal',
    'CC-003': 'normal'
}

for v in data['vectors']:
    if v['modality'] == 'tabular':
        vid = v['vector_id']
        if vid in profiles:
            if 'generation_params' not in v:
                v['generation_params'] = {}
            v['generation_params']['amount_profile'] = profiles[vid]

class IndentDumper(yaml.Dumper):
    def increase_indent(self, flow=False, indentless=False):
        return super(IndentDumper, self).increase_indent(flow, False)

with open('backend/config/vectors.yaml', 'w') as f:
    yaml.dump(data, f, Dumper=IndentDumper, default_flow_style=False, sort_keys=False)
