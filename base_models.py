import numpy as np

import torch
from torch.utils.data import Dataset
from dataloader.augmentations import DataTransform_time

def channel_separation(time, dataset_name='SleepEDFx'):
    # Split each sample into the sensor modalities expected by the model.
    if dataset_name == 'SleepEDFx':
        EEG_channels = time[:-1, :]
        EOG_channel = time[-1, :]
        EOG_channel = EOG_channel[np.newaxis, ...]
        assert EEG_channels.shape == (2, 3000), "EEG channels should be 2"
        assert EOG_channel.shape == (1, 3000)
        return EEG_channels, EOG_channel
    elif dataset_name == 'SleepEDFx_3':
        mod1 = time[:2, :]
        mod2 = time[2:3, :]
        mod3 = time[3:4, :]
        assert mod1.shape == (2, 3000), "SleepEDFx_3 modality 1 should be 2"
        assert mod2.shape == (1, 3000), "SleepEDFx_3 modality 2 should be 1"
        assert mod3.shape == (1, 3000), "SleepEDFx_3 modality 3 should be 1"
        return mod1, mod2, mod3
    elif dataset_name == 'PAMAP2':
        acc_channels = time[:-9, :]
        gyro_channels = time[-9:, :]
        return acc_channels, gyro_channels
    elif dataset_name == 'PAMAP2_3':
        mod1 = time[:9, :]
        mod2 = time[9:18, :]
        mod3 = time[18:27, :]
        return mod1, mod2, mod3
    elif dataset_name == 'UCI-HAR':
        acc_channels = time[:-3, :]
        gyro_channels = time[-3:, :]
        assert acc_channels.shape == (3, 128)
        assert gyro_channels.shape == (3, 128)
        return acc_channels, gyro_channels

class SSLDataSet(Dataset):
    def __init__(self, data, dataset_name='SleepEDFx'):
        super(SSLDataSet, self).__init__()
        self.time = data
        self.dataset_name = dataset_name

    def __getitem__(self, idx):
        time_temp = self.time[idx]
        modalities_temp = channel_separation(time_temp, self.dataset_name)

        # Return original and time-augmented views for each modality plus the sample index.
        modalities = []
        modalities_aug = []
        for modality_temp in modalities_temp:
            modality_temp = modality_temp[np.newaxis, ...]
            modality_aug_temp = DataTransform_time(modality_temp)
            modalities.append(torch.tensor(np.squeeze(modality_temp, axis=0), dtype=torch.float))
            modalities_aug.append(torch.tensor(np.squeeze(modality_aug_temp, axis=0), dtype=torch.float))

        sample = tuple(modalities + modalities_aug + [idx])

        return sample

    def __len__(self):
        return self.time.shape[0]

class FTDataSet(Dataset):
    def __init__(self, data, label, dataset_name='SleepEDFx'):
        super(FTDataSet, self).__init__()
        self.data = data
        self.label = label 
        self.dataset_name = dataset_name

    def __getitem__(self, index):
        data_temp = self.data[index]
        # Finetuning/evaluation uses the original modality tensors and the class label.
        modalities_temp = channel_separation(data_temp, self.dataset_name)
        modalities = [torch.tensor(modality_temp, dtype=torch.float) for modality_temp in modalities_temp]
        label = torch.tensor(self.label[index], dtype=torch.long)
        sample = tuple(modalities + [label])
        return sample

    def __len__(self):
        # print(f"DEBUG: self.data type in len is {type(self.data)}")
        return self.data.shape[0]
