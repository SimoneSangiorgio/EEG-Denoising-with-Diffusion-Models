from signal_functions import edf_spd, signal_spd
from pathinator import *
from torch.utils.data import Dataset
import torch
import mne
import random
import numpy as np

mne.set_log_level('ERROR')

class SPDataset(Dataset):
    def __init__(self, edf_files, seconds=None, useless_channels=None, segment_seconds=None):
        self.edf_files = edf_files
        self.total_seconds = seconds  
        self.useless_channels = useless_channels
        self.segment_seconds = segment_seconds 

    def __len__(self):
        return len(self.edf_files)

    def __getitem__(self, idx):
        edf_path = self.edf_files[idx]


        if self.segment_seconds is not None:
            try:
                raw = mne.io.read_raw_edf(edf_path, preload=True)

                sfreq = raw.info['sfreq']
                total_duration_s = raw.n_times / sfreq


                if total_duration_s < self.segment_seconds:

                    return self.__getitem__(random.randint(0, len(self) - 1))

                max_start_s = total_duration_s - self.segment_seconds
                
                random_start_s = random.uniform(0, max_start_s)
                
                start_sample = int(random_start_s * sfreq)
                end_sample = start_sample + int(self.segment_seconds * sfreq)

                segment_data = raw.get_data(start=start_sample, stop=end_sample)

                if self.useless_channels:
                    segment_data = np.delete(segment_data, [x - 1 for x in self.useless_channels], axis=0)

                spd_matrix = signal_spd(segment_data).squeeze(0)
                return spd_matrix.float()

            except Exception as e:
                print(f"Warning: Could not process {edf_path.name}. Error: {e}. Loading another sample.")
                return self.__getitem__(random.randint(0, len(self) - 1))

        else:
            spd_matrix = edf_spd(edf_file=edf_path, seconds=self.total_seconds, useless_channels=self.useless_channels).squeeze(0)
            return spd_matrix.float()



