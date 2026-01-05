import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
from torch.nn.utils.rnn import pad_sequence

class ProteinDataset(Dataset):
    def __init__(self, hdf5_path):
        self.hdf5_path = hdf5_path
        self.keys = []
        with h5py.File(hdf5_path, 'r') as f:
            self.keys = list(f.keys())
            
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        key = self.keys[idx]
        with h5py.File(self.hdf5_path, 'r') as f:
            data = f[key][:]
            
        # Data shape is (Seq_Len, 22)
        # Features are first 21 columns, Label is last column
        features = torch.tensor(data[:, :-1], dtype=torch.float32)
        labels = torch.tensor(data[:, -1], dtype=torch.float32)
        
        return features, labels

def collate_fn(batch):
    features, labels = zip(*batch)
    
    # Pad sequences to the length of the longest sequence in the batch
    # batch_first=True makes output (Batch, Seq_Len, Feature_Dim)
    padded_features = pad_sequence(features, batch_first=True, padding_value=0.0)
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=-1.0) # Use -1 for padding in labels
    
    # Create a mask for valid positions (where label is not -1)
    mask = (padded_labels != -1.0)
    
    return padded_features, padded_labels, mask

if __name__ == "__main__":
    # Test the loader
    dataset = ProteinDataset(r'c:\CIODS\Quantum_brain_AG\training_set.hdf')
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn, shuffle=True)
    
    for features, labels, mask in loader:
        print(f"Features shape: {features.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Mask shape: {mask.shape}")
        break
