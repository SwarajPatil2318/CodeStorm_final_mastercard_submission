import yaml
import subprocess
import os
import shutil

def run_check_1():
    with open('backend/config/vectors.yaml', 'r') as f:
        data = yaml.safe_load(f)
        
    data['vectors'] = [v for v in data['vectors'] if v['vector_id'] == 'CR-001']
    data['vectors'][0]['generation_params']['ring_size'] = [1000, 2000]
    data['vectors'][0]['generation_params']['fan_out_ratio'] = 100.0

    with open('vectors_tmp.yaml', 'w') as f:
        yaml.dump(data, f)
        
    shutil.copy('backend/config/vectors.yaml', 'backend/config/vectors.yaml.bak')
    shutil.copy('vectors_tmp.yaml', 'backend/config/vectors.yaml')
    
    try:
        result = subprocess.run(
            ['/home/swaraj-patil/MASTER_CARD_HACK/.venv/bin/python', 'backend/engines/run_all_generation.py', '--scenario', 'real_world'],
            capture_output=True,
            text=True
        )
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
    finally:
        shutil.move('backend/config/vectors.yaml.bak', 'backend/config/vectors.yaml')

if __name__ == '__main__':
    run_check_1()
