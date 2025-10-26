from torch.utils.data import DataLoader, Dataset
import pandas as pd 
import tifffile
import torch 
import numpy as np 
import os 


class MRIDataset(Dataset):
    def __init__(self, csv_file, data_dir, transform=None):  # Removed data_train
        self.metadata = csv_file if isinstance(csv_file, pd.DataFrame) else pd.read_csv(csv_file)
        self.data_dir = data_dir
        self.transform = transform
        self.sequence_cols = [
            col.replace('A2_', '') for col in self.metadata.columns 
            if col.startswith('A2_')
        ]

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        images = {}
        for col in self.sequence_cols:
            img_path = os.path.join(self.data_dir, col, row['data_split'], row[f'A2_{col}'])  # Use data_split
            img = tifffile.imread(img_path).astype(np.float32)
            if img.ndim > 2:
                img = img[0]
            img = torch.tensor(img).unsqueeze(0)
            if self.transform:
                img = self.transform(img)
            images[col] = img
        label = int(row['birads'])  # Labels already remapped (0–3)
        return images, label