import h5py
import numpy as np

file_path = r'c:\CIODS\Quantum_brain_AG\training_set.hdf'

try:
    with h5py.File(file_path, 'r') as f:
        keys = list(f.keys())
        print(f"Total keys: {len(keys)}")
        
        for key in keys[:5]:
            data = f[key][:]
            labels = data[:, -1]
            unique_labels = np.unique(labels)
            print(f"Dataset {key}: Shape {data.shape}, Unique labels: {unique_labels}")
            
except Exception as e:
    print(f"Error: {e}")
