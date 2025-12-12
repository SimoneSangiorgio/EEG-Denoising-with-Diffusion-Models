from signal_functions import edf_spd
from torch.utils.data import Dataset
import torch

class SPDataset(Dataset):
    def __init__(self, edf_files_with_labels, seconds=None, useless_channels=None):

        self.edf_files_with_labels = edf_files_with_labels
        self.seconds = seconds
        self.useless_channels = useless_channels

    def __len__(self):
        return len(self.edf_files_with_labels)

    def __getitem__(self, idx):
        edf_path, label = self.edf_files_with_labels[idx]
        

        spd_matrix = edf_spd(
            edf_file=edf_path, 
            seconds=self.seconds, 
            useless_channels=self.useless_channels
        ).squeeze(0).numpy() 
        
        label = torch.tensor(label, dtype=torch.long)
        
        return spd_matrix, label