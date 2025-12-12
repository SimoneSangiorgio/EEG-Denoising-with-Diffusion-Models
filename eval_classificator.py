import numpy as np
import joblib
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import mne
from pyriemann.datasets import sample_gaussian_spd


from pathinator import BASE_DIR, TASK_FOLDER, NOTASK_FOLDER, model_path, models_folder
from signal_functions import signal_spd
from spd_functions import spd_plus, spd_mul, spd_minus
from spd_unet import SPD_UNET
from main import time_size, T
from artefacts import blink_signal, eye_movements_signal, emg_signal, ecg_signal, powerline_signal, respiration_signal, sweating_signal

from sklearn.metrics import accuracy_score, classification_report



model_path = models_folder / "best_model_real_EMG.pth"

artefacts_signal = emg_signal
spd_artefacts = signal_spd(artefacts_signal)

noise_type = "real"

def make_spd_matrix(M, min_eig_val=1e-6):

    if not torch.all(torch.isfinite(M)):
        bad_samples_mask = ~torch.all(torch.isfinite(M.view(M.shape[0], -1)), dim=1)
        identity = torch.eye(M.shape[-1], device=M.device, dtype=M.dtype)
        M[bad_samples_mask] = identity
    
    Msym = (M + M.permute(0, 2, 1)) / 2
    try:
        eigvals, eigvecs = torch.linalg.eigh(Msym)
    except torch.linalg.LinAlgError:
        identity = torch.eye(M.shape[-1], device=M.device, dtype=M.dtype).unsqueeze(0)
        Msym = Msym + 1e-4 * identity
        eigvals, eigvecs = torch.linalg.eigh(Msym)
    
    eigvals_clipped = torch.clamp(eigvals, min=min_eig_val)
    M_spd = torch.bmm(torch.bmm(eigvecs, torch.diag_embed(eigvals_clipped)), eigvecs.permute(0, 2, 1))
    return M_spd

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

def main():

    print("--- 1. Configuration ---")
    EPOCH_DURATION_S = 4
    OVERLAP_S = 1
    useless_channels = [21, 20]
    CLASSIFIER_PATH = BASE_DIR / "models" / "best_model_TangentSpace_SVM.joblib"
    clf = joblib.load(CLASSIFIER_PATH)
    print(f"Classificator: {CLASSIFIER_PATH}")
    first_file = next(TASK_FOLDER.glob('*.edf'), None)
    if first_file is None: raise FileNotFoundError("No EDF.")
    temp_raw = mne.io.read_raw_edf(first_file, preload=False, verbose=False)
    n_channels = len(temp_raw.ch_names) - len(useless_channels)
    denoiser_model = SPD_UNET(n_channels, time_size)
    denoiser_model.load_state_dict(torch.load(model_path, weights_only=True))
    denoiser_model.eval()
    denoiser_model.double()
    print(f"Denoiser: {model_path}")
    beta = torch.linspace(1e-4, 0.08, T, dtype=torch.double)
    alpha = torch.sqrt(1 - beta**2)
    alpha_bar = torch.cumprod(alpha, dim=0)
    beta_bar = torch.sqrt(1 - alpha_bar**2)

    print("\n--- 2. Generation ---")
    X_orig_list, X_noisy_list, X_denoised_list = [], [], []
    y_true_list = []

    def generate_and_collect_batch(file_list, label):
        noise_level = T - 1 

        for file_path in tqdm(file_list, desc=f"Processing class '{'TASK' if label==1 else 'NO-TASK'}'"):
            try:
                raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
                if raw.times[-1] < EPOCH_DURATION_S: continue
                raw.filter(l_freq=1., h_freq=40., fir_design='firwin', verbose=False)
                if useless_channels:
                    ch_names_to_drop = [raw.ch_names[i-1] for i in useless_channels if i-1 < len(raw.ch_names)]
                    raw.drop_channels(ch_names_to_drop)

                events = mne.make_fixed_length_events(raw, duration=EPOCH_DURATION_S, overlap=OVERLAP_S)
                epochs = mne.Epochs(raw, events, tmin=0., tmax=EPOCH_DURATION_S, baseline=None, preload=True, verbose=False)
                
                epochs_data = epochs.get_data()
                if epochs_data.shape[0] == 0: continue
                n_epochs = epochs_data.shape[0]


                X_0_raw_batch = signal_spd(epochs_data).double()


                X_0_batch = make_spd_matrix(X_0_raw_batch)
 
                # 3. Ora procedi usando le matrici originali "pulite"
                t_batch = torch.full((n_epochs,), noise_level, dtype=torch.long)
                # Passiamo X_0_batch (garantito SPD) al processo di forward
                X_noisy_raw_batch, _ = forward_process(X_0_batch, t_batch, alpha_bar, beta_bar, noise_type)
 
                with torch.no_grad():
                    epsilon_pred_batch = denoiser_model(X_noisy_raw_batch, t_batch)
 
                alpha_bar_t = alpha_bar[t_batch].view(-1, 1, 1).double()
                beta_bar_t = beta_bar[t_batch].view(-1, 1, 1).double()
 
                scaled_epsilon_pred = spd_mul(epsilon_pred_batch, beta_bar_t)
                intermediate_matrix = spd_minus(X_noisy_raw_batch, scaled_epsilon_pred)
                X_denoised_raw_batch = spd_mul(intermediate_matrix, 1 / alpha_bar_t)
 
                # 4. Rendi anche i dati rumorosi e denoisati garantiti SPD
                X_noisy_batch = make_spd_matrix(X_noisy_raw_batch)
                X_denoised_batch = make_spd_matrix(X_denoised_raw_batch)
 
                # 5. Aggiungi i dati alle liste
                #    Usa X_0_batch (quello pulito) per la lista originale
                X_orig_list.extend(list(X_0_batch.numpy()))
                X_noisy_list.extend(list(X_noisy_batch.numpy()))
                X_denoised_list.extend(list(X_denoised_batch.numpy()))
                y_true_list.extend([label] * n_epochs)
 
            except Exception as e:
                print(f"\nError {file_path.name}: {e}.")

    task_files = sorted(list(TASK_FOLDER.glob('*.edf')))
    notask_files = sorted(list(NOTASK_FOLDER.glob('*.edf')))
    generate_and_collect_batch(task_files, 1)
    generate_and_collect_batch(notask_files, 0)

    if not y_true_list: raise ValueError("No epoch.")

    X_orig = np.array(X_orig_list)
    X_noisy = np.array(X_noisy_list)
    X_denoised = np.array(X_denoised_list)
    y_true = np.array(y_true_list)

    print("\n--- DEBUG: Analisi delle matrici generate ---")
    diff = np.linalg.norm(X_noisy - X_denoised, ord='fro', axis=(1, 2))
    print(f"Differenza media (norma di Frobenius) tra Noisy e Denoised: {np.mean(diff)}")
    print(f"Differenza massima: {np.max(diff)}")
    print(f"Differenza minima: {np.min(diff)}")
    if np.allclose(X_noisy, X_denoised):
        print("ATTENZIONE: X_noisy e X_denoised sono IDENTICI!")    
    
    print(f"\nGenerazione completata. Totale campioni: {len(y_true)}")

    print("\n--- 3. Esecuzione della validazione sui 3 dataset ---")
    print("Esecuzione delle predizioni...")
    pred_orig = clf.predict(X_orig)
    pred_noisy = clf.predict(X_noisy)
    pred_denoised = clf.predict(X_denoised)
    acc_orig = accuracy_score(y_true, pred_orig)
    acc_noisy = accuracy_score(y_true, pred_noisy)
    acc_denoised = accuracy_score(y_true, pred_denoised)
    print("\n--- 4. Risultati della validazione del denoiser ---")
    print("\n--- Accuratezza della Classificazione ---")
    print(f"Original:   {acc_orig:.2%}")
    print(f"Noisy:      {acc_noisy:.2%}")
    print(f"Denoised:   {acc_denoised:.2%}")
    performance_drop = acc_orig - acc_noisy
    performance_recovery = acc_denoised - acc_noisy
    recovery_percentage = (performance_recovery / performance_drop) * 100 if performance_drop > 0 else 0
    print("\n--- Analisi della Performance ---")
    print(f"Il rumore ha causato un calo di accuratezza di: {performance_drop:.2%}")
    print(f"Il denoising ha recuperato: {performance_recovery:.2%}")
    print(f"Percentuale di performance recuperata: {recovery_percentage:.2f}%")
    plt.figure(figsize=(10, 6))
    bars = plt.bar(['Original', 'Noisy', 'Denoised'], [acc_orig, acc_noisy, acc_denoised], color=['#4CAF50', '#F44336', '#2196F3'])
    plt.ylabel('Classification Accuracy')
    plt.title('Evaluation of Denoising Effectiveness Using a Classifier')
    plt.ylim(0, 1.05)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f'{yval:.2%}', ha='center', va='bottom')
    plt.show()
    print("\n--- Report Dettagliato: Original ---")
    print(classification_report(y_true, pred_orig, target_names=['No-Task', 'Task'], zero_division=0))
    print("\n--- Report Dettagliato: Noisy ---")
    print(classification_report(y_true, pred_noisy, target_names=['No-Task', 'Task'], zero_division=0))
    print("\n--- Report Dettagliato: Denoised ---")
    print(classification_report(y_true, pred_denoised, target_names=['No-Task', 'Task'], zero_division=0))

if __name__ == '__main__':
    main()

