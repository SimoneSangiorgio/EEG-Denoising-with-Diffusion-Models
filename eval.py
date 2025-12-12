import torch
import re  # Per le espressioni regolari
from pathlib import Path
from tqdm import tqdm

import torch
import random
import logging
import warnings
import numpy as np
from scipy.linalg import cholesky, LinAlgError
from torch.utils.data import DataLoader
from pyriemann.datasets import sample_gaussian_spd
from skimage.metrics import structural_similarity as ssim

# Local imports (assuming these files exist and are correct)
from signal_functions import edf_spd
from spd_functions import spd_plus, spd_mul, spd_minus, spd_dis, spd_logm
from plotter import *
from spd_unet import SPD_UNET
from dataloader import SPDataset
from main import dataset_files, seconds, useless_channels, batch_size, time_size, T, reference_signal_info, reference_edf_file
from pathinator import *
from artefacts import blink_signal, eye_movements_signal, emg_signal, ecg_signal, powerline_signal, respiration_signal, sweating_signal
from signal_functions import *

# --- Configuration & Setup ---
warnings.filterwarnings("ignore")
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%I:%M:%S")

# --- Function Definitions ---

seconds = 10

model_path = models_folder / "best_model_real_EMG.pth"

#blink_signal + eye_movements_signal + emg_signal + ecg_signal + powerline_signal + respiration_signal + sweating_signal
artefacts_signal = emg_signal
spd_artefacts = signal_spd(artefacts_signal)

noise_type = "real"

def forward_process(X_0, t, alpha_bar, beta_bar, noise_type):
    alpha_bar_t = alpha_bar[t].unsqueeze(1).unsqueeze(2)
    beta_bar_t = beta_bar[t].unsqueeze(1).unsqueeze(2)

    if noise_type == "gaussian":
        mean = np.eye(X_0.shape[1])
        sigma_noise = 1.0
        epsilon_true = torch.tensor(sample_gaussian_spd(X_0.shape[0], mean, sigma_noise, n_jobs=6))
       
    elif noise_type == "real":
        indices = torch.randint(0, spd_artefacts.shape[0], (X_0.shape[0],))
        epsilon_true = spd_artefacts[indices].double()

    X_t = spd_plus(spd_mul(X_0, alpha_bar_t), spd_mul(epsilon_true, beta_bar_t))

    return X_t, epsilon_true


def eval_loss(model, dataloader, T, alpha_bar, beta_bar):
    model.eval()
    total_loss = 0
    count = 0

    with torch.no_grad():
        for X_0 in dataloader:
            batch_size_current = X_0.shape[0]
            t = torch.randint(1, T, (batch_size_current,))

            X_t, epsilon_true = forward_process(X_0, t, alpha_bar, beta_bar, noise_type)
            epsilon_pred = model(X_t.double(), t)
            loss_val = spd_dis(epsilon_true, epsilon_pred).mean().item()

            total_loss += loss_val
            count += 1
            if count % 10 == 0:
                print(f"  Processed {count} batches...")

    avg_loss = total_loss / count if count > 0 else 0
    print(f"Final Average Evaluation Loss: {avg_loss:.6f}")
    return avg_loss

def spd_snr(C_original, C_denoised):
    assert C_original.shape == C_denoised.shape, "same dimensions matrices"
    
    signal_power = torch.sum(C_original**2, dim=[1, 2])
    noise_power = torch.sum((C_original - C_denoised)**2, dim=[1, 2])
    
    noise_power = torch.clamp(noise_power, min=1e-10)
    
    snr = 10 * torch.log10(signal_power / noise_power)
    return snr

def spd_le_dis(X1, X2):
    log_X1 = spd_logm(X1)
    log_X2 = spd_logm(X2)
    diff_log = log_X1 - log_X2
    distance = torch.norm(diff_log, p='fro', dim=(1, 2))**2
    return distance


def evaluate_full_dataset(model, dataloader, T, alpha_bar, beta_bar):

    model.eval()

    all_dist_noisy, all_dist_denoised = [], []
    all_snr_noisy, all_snr_denoised = [], []
    all_le_dist_noisy, all_le_dist_denoised = [], []
    all_ssim_noisy, all_ssim_denoised = [], []

    noise_level = T - 1  

    t_test = torch.full((dataloader.batch_size,), noise_level, dtype=torch.long)

    with torch.no_grad():
        for X_0 in tqdm(dataloader, desc="Evaluating Dataset"):
            X_0 = X_0.double()
            
            current_batch_size = X_0.shape[0]
            if current_batch_size != dataloader.batch_size:
                t_test = torch.full((current_batch_size,), noise_level, dtype=torch.long)

            X_noisy, _ = forward_process(X_0, t_test, alpha_bar, beta_bar, noise_type) 

            epsilon_pred = model(X_noisy, t_test)

            alpha_bar_t = alpha_bar[t_test].unsqueeze(1).unsqueeze(2).double()
            beta_bar_t = beta_bar[t_test].unsqueeze(1).unsqueeze(2).double()
            
            scaled_epsilon_pred = spd_mul(epsilon_pred, beta_bar_t)
            intermediate_matrix = spd_minus(X_noisy, scaled_epsilon_pred)
            X_denoised = spd_mul(intermediate_matrix, 1 / alpha_bar_t)

            dist_noisy_batch = spd_dis(X_0, X_noisy)
            dist_denoised_batch = spd_dis(X_0, X_denoised)
            snr_noisy_batch = spd_snr(X_0, X_noisy)
            snr_denoised_batch = spd_snr(X_0, X_denoised)
            le_dist_noisy_batch = spd_le_dis(X_0, X_noisy)
            le_dist_denoised_batch = spd_le_dis(X_0, X_denoised)  
            ssim_noisy_batch = [ssim(x0.numpy(), xn.numpy(), data_range=xn.numpy().max() - xn.numpy().min()) for x0, xn in zip(X_0, X_noisy)]
            ssim_denoised_batch = [ssim(x0.numpy(), xd.numpy(), data_range=xd.numpy().max() - xd.numpy().min()) for x0, xd in zip(X_0, X_denoised)]                      
            
            all_dist_noisy.extend(dist_noisy_batch.numpy())
            all_dist_denoised.extend(dist_denoised_batch.numpy())
            all_snr_noisy.extend(snr_noisy_batch.numpy())
            all_snr_denoised.extend(snr_denoised_batch.numpy())
            all_le_dist_noisy.extend(le_dist_noisy_batch.numpy())
            all_le_dist_denoised.extend(le_dist_denoised_batch.numpy())
            all_ssim_noisy.extend(ssim_noisy_batch)
            all_ssim_denoised.extend(ssim_denoised_batch)


    mean_dist_noisy = np.mean(all_dist_noisy)
    std_dist_noisy = np.std(all_dist_noisy)
    mean_dist_denoised = np.mean(all_dist_denoised)
    std_dist_denoised = np.std(all_dist_denoised)

    mean_snr_noisy = np.mean(all_snr_noisy)
    std_snr_noisy = np.std(all_snr_noisy)
    mean_snr_denoised = np.mean(all_snr_denoised)
    std_snr_denoised = np.std(all_snr_denoised)

    mean_le_dist_noisy = np.mean(all_le_dist_noisy)
    std_le_dist_noisy = np.std(all_le_dist_noisy)
    mean_le_dist_denoised = np.mean(all_le_dist_denoised)
    std_le_dist_denoised = np.std(all_le_dist_denoised)

    mean_ssim_noisy = np.mean(all_ssim_noisy)
    std_ssim_noisy = np.std(all_ssim_noisy)
    mean_ssim_denoised = np.mean(all_ssim_denoised)
    std_ssim_denoised = np.std(all_ssim_denoised)
    

    print("\n" + "="*50)
    print("--- Full Dataset Evaluation Report ---")
    print("="*50)
    print(f"Evaluated on {len(all_dist_noisy)} samples.")
    print("\n--- Geodesic Distance (Lower is Better) ---")
    print(f"Original vs. Noisy:   {mean_dist_noisy:.4f} ± {std_dist_noisy:.4f}")
    print(f"Original vs. Denoised: {mean_dist_denoised:.4f} ± {std_dist_denoised:.4f}")
    print(f"-> Average Distance Reduction: {mean_dist_noisy - mean_dist_denoised:.4f}")

    print("\n--- SNR (Higher is Better) ---")
    print(f"Original vs. Noisy:   {mean_snr_noisy:.4f} ± {std_snr_noisy:.4f}")
    print(f"Original vs. Denoised: {mean_snr_denoised:.4f} ± {std_snr_denoised:.4f}")
    print(f"-> Average SNR Increase: {mean_snr_denoised - mean_snr_noisy:.4f}")

    print("\n--- Log-Euclidean Distance (Lower is Better) ---")
    print(f"Original vs. Noisy:   {mean_le_dist_noisy:.4f} ± {std_le_dist_noisy:.4f}")
    print(f"Original vs. Denoised: {mean_le_dist_denoised:.4f} ± {std_le_dist_denoised:.4f}")
    print(f"-> Average Log-Euclidean Distance Reduction: {mean_le_dist_noisy - mean_le_dist_denoised:.4f}")

    print("\n--- Structural Similarity (SSIM) (Higher is Better) ---")
    print(f"Original vs. Noisy:   {mean_ssim_noisy:.4f} ± {std_ssim_noisy:.4f}")
    print(f"Original vs. Denoised: {mean_ssim_denoised:.4f} ± {std_ssim_denoised:.4f}")
    print(f"-> Average SSIM Increase: {mean_ssim_denoised - mean_ssim_noisy:.4f}")

    print("="*50 + "\n")

    results = { "mean_dist_noisy": mean_dist_noisy, "std_dist_noisy": std_dist_noisy, "mean_dist_denoised": mean_dist_denoised, "std_dist_denoised": std_dist_denoised, "mean_snr_noisy": mean_snr_noisy, "std_snr_noisy": std_snr_noisy, "mean_snr_denoised": mean_snr_denoised, "std_snr_denoised": std_snr_denoised }
    return results

def main():

    print("--- 1. Running Single Sample Denoising Demo ---")

    beta = torch.linspace(1e-4, 0.08, T)
    alpha = torch.sqrt(1 - beta**2)
    alpha_bar = torch.cumprod(alpha, dim=0)
    beta_bar = torch.sqrt(1 - alpha_bar**2)

    #edf_file = random.choice(dataset_files)
    edf_file = reference_edf_file
    print(f"Loading data from: {edf_file.name}")
    X_0 = edf_spd(edf_file, seconds, useless_channels)

    print(f"Loading model from: {model_path}")
    model = SPD_UNET(X_0.shape[1], time_size)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    noise_quantity = T - 1 
    t_test = torch.tensor([noise_quantity])
    X_noisy, epsilon_true = forward_process(X_0.double(), t_test, alpha_bar, beta_bar, noise_type)

    with torch.no_grad():
        epsilon_pred = model(X_noisy, t_test)

    alpha_bar_t = alpha_bar[t_test].unsqueeze(1).unsqueeze(2).double()
    beta_bar_t = beta_bar[t_test].unsqueeze(1).unsqueeze(2).double()

    scaled_epsilon_pred = spd_mul(epsilon_pred, beta_bar_t)
    intermediate_matrix = spd_minus(X_noisy, scaled_epsilon_pred)
    X_denoised = spd_mul(intermediate_matrix, 1 / alpha_bar_t)

    dist_noisy = spd_dis(X_0.double(), X_noisy.double()).item()
    dist_denoised = spd_dis(X_0.double(), X_denoised.double()).item()
    snr_noisy = spd_snr(X_0.double(), X_noisy.double()).item()
    snr_denoised = spd_snr(X_0.double(), X_denoised.double()).item()

    print("\n--- Metrics for Single Sample ---")
    print(f"Geodesic Distance (Original vs Noisy):   {dist_noisy:.4f}")
    print(f"Geodesic Distance (Original vs Denoised): {dist_denoised:.4f}")
    print(f"\nSNR (Original vs Noisy):                  {snr_noisy:.4f}")
    print(f"SNR (Original vs Denoised):               {snr_denoised:.4f}")
    print(f"\nGeodesic Distance Reduction:              {dist_noisy - dist_denoised:.4f}")
    print(f"SNR Increase:                             {snr_denoised - snr_noisy:.4f}")

    plot_three_spd_matrices(
        X_0[0],
        X_noisy[0].detach().numpy(),
        X_denoised[0].detach().numpy(),
        titles=["Original SPD", "Noisy SPD", "Denoised SPD"]
    )

    spd_dataset = SPDataset(dataset_files, seconds, useless_channels)
    dataloader = DataLoader(spd_dataset, batch_size, shuffle=False, num_workers=4)
    evaluate_full_dataset(model, dataloader, T, alpha_bar, beta_bar)






    '''# --- Full Dataset Evaluation ---
    print("\n--- 2. Running Full Dataset Evaluation ---")
    spd_dataset = SPDataset(dataset_files, seconds, useless_channels)
    dataloader = DataLoader(spd_dataset, batch_size, shuffle=False, num_workers=4)

    eval_loss(model, dataloader, T, alpha_bar, beta_bar)'''


'''
    print("\n--- 2. Generating and Saving Full Datasets ---")
    
    noise_level = T - 1
    
    with torch.no_grad():
        for edf_file in tqdm(dataset_files, desc="Processing files"):
            
            filename_stem = edf_file.stem
            
            match = re.match(r"Subject(\d+)_(\d)", filename_stem, re.IGNORECASE)
            
            if not match:
                print(f"\nSkipping file with unexpected name format: {edf_file.name}")
                continue
                
            subject_num = int(match.group(1))
            run_num = int(match.group(2))
            

            if run_num == 2:
                task_type = "task"
            elif run_num == 1:
                task_type = "notask"
            else:
                print(f"\nSkipping file with unknown run number: {edf_file.name}")
                continue

            new_filename = f"Subject{subject_num:02d}_{run_num}.pt"
            
            X_0 = edf_spd(edf_file, seconds, useless_channels)
            
            if X_0 is None or X_0.shape[0] == 0:
                print(f"\nCould not generate SPD for {edf_file.name}, skipping.")
                continue

            t = torch.tensor([noise_level])
            X_noisy, _ = forward_process(X_0.double(), t, alpha_bar, beta_bar)
            epsilon_pred = model(X_noisy, t)
            
            alpha_bar_t = alpha_bar[t].unsqueeze(1).unsqueeze(2).double()
            beta_bar_t = beta_bar[t].unsqueeze(1).unsqueeze(2).double()
            scaled_epsilon_pred = spd_mul(epsilon_pred, beta_bar_t)
            intermediate_matrix = spd_minus(X_noisy, scaled_epsilon_pred)
            X_denoised = spd_mul(intermediate_matrix, 1 / alpha_bar_t)

            torch.save(X_0.squeeze(0).cpu(), spd_original_FOLDER / task_type / new_filename)
            torch.save(X_noisy.squeeze(0).cpu(), spd_noisy_FOLDER / task_type / new_filename)
            torch.save(X_denoised.squeeze(0).cpu(), spd_denoised_FOLDER / task_type / new_filename)

    print("\n--- Generation and Saving Complete ---")
    print(f"All processed files have been saved to their respective task/notask subdirectories.")'''


if __name__ == '__main__':
    main()