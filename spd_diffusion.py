import torch
from torch import optim
import logging
import warnings
import numpy as np
import random
from pyriemann.datasets import sample_gaussian_spd

from torch.utils.data import DataLoader

from signal_functions import *
from artefacts import blink_signal, eye_movements_signal, emg_signal, ecg_signal, powerline_signal, respiration_signal, sweating_signal
from spd_functions import *
from plotter import *
from main import *
from spd_unet import SPD_UNET
from dataloader import SPDataset

warnings.filterwarnings("ignore")

logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%I:%M:%S")

# X: SPD matrix
# t: time steps
# T: tot time steps

#blink_signal + eye_movements_signal + emg_signal + ecg_signal + powerline_signal + respiration_signal + sweating_signal

artefacts_signal = emg_signal
spd_artefacts = signal_spd(artefacts_signal)


def riemannian_nsr_loss(epsilon_true, epsilon_pred, eps=1e-8):
    riemannian_noise_power = spd_dis(epsilon_true, epsilon_pred)
    identity = torch.eye(
        epsilon_true.shape[1], 
        dtype=epsilon_true.dtype, 
        device=epsilon_true.device
    ).unsqueeze(0).repeat(epsilon_true.shape[0], 1, 1)
    riemannian_signal_power = spd_dis(epsilon_true, identity) + eps
    nsr = riemannian_noise_power / riemannian_signal_power
    loss = torch.log(1 + nsr)
    return loss.mean()


def loss(model, X_0, T, noise_type):
    
    if noise_type == "gaussian":
        mean = np.eye(X_0.shape[1])
        sigma_noise = 1
        epsilon_true = torch.tensor(sample_gaussian_spd(X_0.shape[0], mean, sigma_noise, n_jobs=6))
    
    elif noise_type == "real":
   
        indices = torch.randint(0, spd_artefacts.shape[0], (X_0.shape[0],))
        epsilon_true = spd_artefacts[indices].double()

    # ------FORWARD PROCESS--------

    beta = torch.linspace(1e-4, 0.08, T)
    alpha = torch.sqrt(1 - beta**2)
    alpha_bar = torch.cumprod(alpha, dim=0)
    beta_bar = torch.sqrt(1 - alpha_bar**2)

    t = torch.randint(1, T, (X_0.shape[0],))
    alpha_bar_t = alpha_bar[t].unsqueeze(1).unsqueeze(2)
    beta_bar_t = beta_bar[t].unsqueeze(1).unsqueeze(2)
    
    X_t = spd_plus(spd_mul(X_0, alpha_bar_t), spd_mul(epsilon_true, beta_bar_t))

    epsilon_pred = model(X_t, t)
    
    final_loss = spd_dis(epsilon_true, epsilon_pred).mean()
    #final_loss = riemannian_nsr_loss(epsilon_true, epsilon_pred)
    
    return final_loss


def train(dataset_files, batch_size, time_size, lr, epochs, T, val_split=0.15):

    random.shuffle(dataset_files)
    split_idx = int(len(dataset_files) * (1 - val_split))
    train_files = dataset_files[:split_idx]
    val_files = dataset_files[split_idx:]

    logging.info(f"Training on {len(train_files)} files, validating on {len(val_files)} files.")

    segment_duration_train = 10
    logging.info(f"Using random segments of {segment_duration_train} seconds for training and validation.")
    
    train_dataset = SPDataset(train_files, segment_seconds=segment_duration_train, useless_channels=useless_channels)
    val_dataset = SPDataset(val_files, segment_seconds=segment_duration_train, useless_channels=useless_channels)

    train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size, shuffle=False, num_workers=4, pin_memory=True)        

    edf_file = dataset_files[0]

    sample_signal = edf_signal(edf_file, segment_duration_train, useless_channels)
    spd_matrix = signal_spd(sample_signal)

    TRAINING_NOISE = "real"

    model = SPD_UNET(spd_matrix.shape[1], time_size)
    model.double()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    train_loss_history = []
    val_loss_history = []
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        # --- TRAINING PHASE ---
        model.train()
        running_train_loss = 0.0

        for batch_idx, X_0 in enumerate(train_dataloader):
            optimizer.zero_grad()
            
            if X_0.shape[0] == 0:
                continue

            loss_val = loss(model, X_0, T, TRAINING_NOISE)
            loss_val.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_train_loss += loss_val.item()
            
        avg_train_loss = running_train_loss / len(train_dataloader)
        train_loss_history.append(avg_train_loss)

        # --- VALIDATION PHASE ---
        model.eval()
        running_val_loss = 0.0
        if len(val_dataloader) > 0: 
            with torch.no_grad():
                for X_0_val in val_dataloader:
                    if X_0_val.shape[0] == 0:
                        continue
                    val_loss = loss(model, X_0_val, T, TRAINING_NOISE)
                    running_val_loss += val_loss.item()
            
            avg_val_loss = running_val_loss / len(val_dataloader)
            val_loss_history.append(avg_val_loss)
        else:
            avg_val_loss = 0.0 

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch} - Avg Train Loss: {avg_train_loss:.6f} - Avg Val Loss: {avg_val_loss:.6f} - LR: {current_lr:.6f}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss and len(val_dataloader) > 0:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), models_folder / f"best_model_{TRAINING_NOISE}_test.pth")
            print(f"Saved new best model ({TRAINING_NOISE} noise) at epoch {epoch} with validation loss {best_val_loss:.6f}")

        if epoch % 100 == 0:
            torch.save(model.state_dict(), models_folder / f"model_{TRAINING_NOISE}_epoch_{epoch}.pth")

    plot_loss(train_loss_history, val_loss_history)
    
    return model

if __name__ == '__main__':
   train(dataset_files, batch_size, time_size, lr, epochs, T, val_split=0.15)



