import torch
import math
import random

from plotter import *
from main import *

def eog(type, reference_signal, seconds):

    signal_abs_values = np.abs(reference_signal)
    mean_amplitude = np.mean(signal_abs_values)
    sampling_rate = reference_signal.shape[1] / seconds
    t = torch.linspace(0, seconds, steps = int(seconds * sampling_rate))
    #print(mean_amplitude)

    if type == 'blink':

        frequency_range = (2, 4)
        amplitude_scale = (10, 20)
        amplitude_range = tuple(mean_amplitude * factor for factor in amplitude_scale)

        amplitude = torch.empty(1).uniform_(amplitude_range[0], amplitude_range[1]).item()
        #print(amplitude)
        frequency = torch.empty(1).uniform_(frequency_range[0], frequency_range[1]).item()
        eog_signal = amplitude * torch.sin(2 * math.pi * frequency * t)
        eog_signal = torch.minimum(eog_signal, torch.zeros_like(eog_signal)) #
    
        cycles = int(frequency*seconds)
        #print(cycles)
        windows = random.sample(range(1, cycles), random.randint(round(seconds/6), round(seconds/3)))
        #print(windows)

    if type == 'lateral eye movements':

        frequency_range = (0.35, 1)
        amplitude_scale = (5, 10)
        amplitude_range = tuple(mean_amplitude * factor for factor in amplitude_scale)

        amplitude = torch.empty(1).uniform_(amplitude_range[0], amplitude_range[1]).item()
        frequency = torch.empty(1).uniform_(frequency_range[0], frequency_range[1]).item()
        eog_signal = amplitude * torch.sin(2 * math.pi * frequency * t)
        eog_signal = torch.maximum(eog_signal, eog_signal/2)

        cycles = int(frequency*seconds)
        #print(cycles)

        windows = random.sample(range(1, cycles), random.randint(round(seconds/6), round(seconds/3)))
        #print(windows)

    window_total = np.zeros_like(t)

    for window in windows:
        window_signal = np.where((t >= (window/frequency)) & (t <= (window/frequency) + (1/frequency)), 1, 0)
        window_total += window_signal

    eog_signal *= window_total
    
    eog_signal = np.expand_dims(eog_signal.numpy(), axis=0)

    return eog_signal


def emg(reference_signal, seconds):

    signal_abs_values = np.abs(reference_signal)
    mean_amplitude = np.mean(signal_abs_values)
    sampling_rate = reference_signal.shape[1] / seconds
    t = torch.linspace(0, seconds, steps=int(seconds * sampling_rate))

    amplitude_scale = (15, 30) 
    amplitude_range = tuple(mean_amplitude * factor for factor in amplitude_scale)
    amplitude = torch.empty(1).uniform_(amplitude_range[0], amplitude_range[1]).item()

    emg_signal = amplitude * torch.randn(t.shape)

    num_bursts = random.randint(round(seconds/4), round(seconds/2))
    burst_duration_sec = torch.empty(1).uniform_(0.5, 2.0).item() 
    burst_duration_samples = int(burst_duration_sec * sampling_rate)
    
    window_total = np.zeros_like(t)
    
    for _ in range(num_bursts):
        start_index = random.randint(0, len(t) - burst_duration_samples)
        window_total[start_index : start_index + burst_duration_samples] = 1

    emg_signal *= window_total
    emg_signal = np.expand_dims(emg_signal.numpy(), axis=0)

    return emg_signal


def ecg(reference_signal, seconds):

    signal_abs_values = np.abs(reference_signal)
    mean_amplitude = np.mean(signal_abs_values)
    sampling_rate = reference_signal.shape[1] / seconds
    

    amplitude_scale = (10, 25)
    amplitude_range = tuple(mean_amplitude * factor for factor in amplitude_scale)
    r_peak_amp = torch.empty(1).uniform_(amplitude_range[0], amplitude_range[1]).item()

    heart_rate_hz = torch.empty(1).uniform_(1.0, 1.5).item()
    beat_duration_samples = int(sampling_rate / heart_rate_hz)

    p_amp = r_peak_amp * torch.empty(1).uniform_(0.08, 0.15).item()
    q_amp = r_peak_amp * torch.empty(1).uniform_(-0.1, -0.05).item() 
    s_amp = r_peak_amp * torch.empty(1).uniform_(-0.2, -0.1).item()  
    t_amp = r_peak_amp * torch.empty(1).uniform_(0.15, 0.25).item()


    p_dur_sec = 0.08
    qrs_dur_sec = 0.1
    t_dur_sec = 0.16


    single_beat_template = torch.zeros(beat_duration_samples)
    
    def make_gaussian(duration_sec, amp):
        n_samples = int(duration_sec * sampling_rate)
        x = torch.linspace(-2, 2, n_samples)
        sigma = 1.0 
        gaussian = amp * torch.exp(- (x**2) / (2 * sigma**2))
        return gaussian


    p_wave = make_gaussian(p_dur_sec, p_amp)
    p_start = int(0.1 * beat_duration_samples) 
    single_beat_template[p_start : p_start + len(p_wave)] = p_wave


    qrs_start = p_start + len(p_wave) + int(0.04 * sampling_rate) 
    qrs_n_samples = int(qrs_dur_sec * sampling_rate)
    
    q_n = qrs_n_samples // 4
    r_n = qrs_n_samples // 2
    s_n = qrs_n_samples - q_n - r_n
    
    q_wave = torch.linspace(0, q_amp, q_n)
    r_wave = torch.cat([torch.linspace(q_amp, r_peak_amp, r_n//2), torch.linspace(r_peak_amp, s_amp, r_n - r_n//2)])
    s_wave = torch.linspace(s_amp, 0, s_n)
    qrs_complex = torch.cat([q_wave, r_wave, s_wave])
    single_beat_template[qrs_start : qrs_start + len(qrs_complex)] = qrs_complex

    t_wave = make_gaussian(t_dur_sec, t_amp)
    t_start = qrs_start + len(qrs_complex) + int(0.06 * sampling_rate)
    single_beat_template[t_start : t_start + len(t_wave)] = t_wave
    
    n_samples_total = int(seconds * sampling_rate)
    ecg_signal = torch.zeros(n_samples_total)
    
    num_beats = int(seconds * heart_rate_hz)
    
    for i in range(num_beats):
        start_index = i * beat_duration_samples
        if start_index + beat_duration_samples < n_samples_total:
            ecg_signal[start_index : start_index + beat_duration_samples] = single_beat_template

    ecg_signal = np.expand_dims(ecg_signal.numpy(), axis=0)
    return ecg_signal

def power_line_noise(reference_signal, seconds, line_frequency=50.0):

    signal_abs_values = np.abs(reference_signal)
    mean_amplitude = np.mean(signal_abs_values)
    sampling_rate = reference_signal.shape[1] / seconds
    t = torch.linspace(0, seconds, steps=int(seconds * sampling_rate))

    amplitude_scale = (0.5, 2.0)
    amplitude_range = tuple(mean_amplitude * factor for factor in amplitude_scale)
    amplitude = torch.empty(1).uniform_(amplitude_range[0], amplitude_range[1]).item()

    noise_signal = amplitude * torch.sin(2 * math.pi * line_frequency * t)
    
    noise_signal = np.expand_dims(noise_signal.numpy(), axis=0)
    return noise_signal

def respiration_sweating(type, reference_signal, seconds):

    signal_abs_values = np.abs(reference_signal)
    mean_amplitude = np.mean(signal_abs_values)
    sampling_rate = reference_signal.shape[1] / seconds
    t = torch.linspace(0, seconds, steps=int(seconds * sampling_rate))

    amplitude_scale = (5, 15)
    amplitude_range = tuple(mean_amplitude * factor for factor in amplitude_scale)

    if type == "respiration":    
        amp = torch.empty(1).uniform_(amplitude_range[0], amplitude_range[1]).item()
        freq = torch.empty(1).uniform_(0.1, 0.3).item() 

    if type == "sweating":
        amp = torch.empty(1).uniform_(amplitude_range[0]/2, amplitude_range[1]/2).item()
        freq = torch.empty(1).uniform_(0.05, 0.1).item() 

    drift_signal = amp * torch.sin(2 * math.pi * freq * t)

    drift_signal = np.expand_dims(drift_signal.numpy(), axis=0)
    return drift_signal

blink_monosignal = eog('blink', reference_signal, seconds)
factors_blink = [1.0, 1.0, 0.6, 0.6, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

eye_movements_monosignal = eog('lateral eye movements', reference_signal, seconds)
factors_eye_movement = [-1.0, 1.0, 0.0, 0.0, -0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

emg_monosignal = emg(reference_signal, seconds)
# EMG: temporal (T3, T4) frontal (Fp1, Fp2, F7, F8)
factors_emg = [0.6, 0.6, 0.1, 0.1, 1.0, 1.0, 0.8, 0.8, 0.05, 0.05, 0.0, 0.0, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]

ecg_monosignal = ecg(reference_signal, seconds)
# ECG: left temporal auricolar (T3, T5)
factors_ecg = [0.1, 0.0, 0.4, 0.1, 0.8, 0.2, 0.3, 0.1, 0.5, 0.2, 0.6, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]

powerline_monosignal = power_line_noise(reference_signal, seconds, line_frequency=50.0)
factors_powerline = [1.0] * 19

respiration_monosignal = respiration_sweating("respiration", reference_signal, seconds)
# all but + frontal
factors_respiration = [0.8, 0.8, 0.6, 0.6, 0.5, 0.5, 0.7, 0.7, 0.4, 0.4, 0.3, 0.3, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1, 0.1]

sweating_monosignal = respiration_sweating("sweating",reference_signal, seconds)
# all but + frontal
factors_sweating = [0.8, 0.8, 0.6, 0.6, 0.5, 0.5, 0.7, 0.7, 0.4, 0.4, 0.3, 0.3, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1, 0.1]

def artefact_signal(artefacts, factors):
    multichannel_artefacts = np.vstack([artefacts * f for f in factors])
    return multichannel_artefacts

blink_signal = artefact_signal(blink_monosignal, factors_blink)
eye_movements_signal = artefact_signal(eye_movements_monosignal, factors_eye_movement)
emg_signal = artefact_signal(emg_monosignal, factors_emg)
ecg_signal = artefact_signal(ecg_monosignal, factors_ecg)
powerline_signal = artefact_signal(powerline_monosignal, factors_powerline)
respiration_signal = artefact_signal(respiration_monosignal, factors_respiration)
sweating_signal = artefact_signal(sweating_monosignal, factors_respiration)


artefacts_signal = ecg_signal
spd_artefacts = signal_spd(artefacts_signal)


def plottartifacts(artefacts_signal, n_ch = None):
    plot_signal(artefacts_signal, reference_signal_info, n_ch)
    plot_signal(artefacts_signal + reference_signal, reference_signal_info, n_ch)
    plot_spd_matrix(spd_artefacts)
    plot_spd_matrix(reference_spd)
    plot_spd_matrix(spd_artefacts + reference_spd)


#plottartifacts(artefacts_signal)
#plot_signal(reference_signal, reference_signal_info)












