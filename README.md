# EEG Denoising with Diffusion Models on the SPD Manifold

A Denoising Diffusion Probabilistic Model (DDPM) adapted to the manifold of Symmetric
Positive Definite (SPD) matrices, used to remove physiological artifacts from EEG
covariance matrices and improve signal quality for downstream analysis.

Academic project, Sapienza University of Rome — with G. Cakoni.

<p align="center">
  <img src="media/eeg_noising_denoising_flow.png" width="720" alt="Forward noising and learned denoising of EEG covariance matrices on the SPD manifold">
  <br><em>Forward noising and learned denoising of EEG covariance matrices on the SPD manifold</em>
</p>

## The problem

EEG recordings are routinely corrupted by physiological artifacts: ocular (EOG),
muscular (EMG) and cardiac (ECG) activity. These degrade reliability in brain-computer
interface and clinical applications.

Two assumptions in standard diffusion models do not hold here:

- **The noise model.** Standard DDPMs corrupt data with isotropic Gaussian noise, which
  does not reflect the structure of real physiological artifacts.
- **The geometry.** EEG covariance matrices are SPD, and SPD matrices live on a
  Riemannian manifold, not in Euclidean space. A model that adds and subtracts noise
  in the Euclidean sense can leave the manifold entirely, producing matrices that are no
  longer valid covariances.

## Why denoise in SPD space

The map from a raw signal to its covariance matrix is well defined; its inverse is not.
A single covariance matrix can be produced by infinitely many different signals, so the
original waveform cannot be recovered from the SPD representation alone. The method
therefore works on covariance matrices directly, which is also the representation used
by Riemannian classifiers downstream.

## Approach

- **Manifold-aware DDPM.** The forward and reverse processes are defined with Riemannian
  operations (log/exp maps, geodesic distance) so that every intermediate sample stays
  on the SPD manifold.
- **SPD-aware UNet.** The denoising network is a UNet modified with two specialized
  layers, `SPDTransform` and `SPDRectified`, which constrain the output to remain SPD.
- **Realistic corruption.** Instead of isotropic Gaussian noise alone, the forward
  process injects noise simulated from real physiological artifacts (EOG/EMG/ECG), so
  the model learns to reverse the kind of corruption it will actually encounter.
- **Extrinsic evaluation.** Beyond distance metrics, a tangent-space SVM classifier is
  trained on the denoised matrices to check whether denoising actually helps a
  downstream task, rather than only improving a reconstruction score.

### Forward process

```
while not converged do
    Sample clean SPD matrix: X0 ~ q(X0)
    Sample timestep:         t  ~ Uniform{1, ..., T}
    Sample noise:            ε  ~ Noise(Gaussian / Artifact)
    Compute noised sample:   Xt = ᾱt ⊙ X0 ⊕ β̄t ⊙ ε
    Take gradient step on    ∇θ ‖ε − εθ(Xt, t)‖²
end while
```

`⊙` and `⊕` are the manifold-aware analogues of scaling and addition.

## Results

With realistic EMG artifacts:

| Metric | Before | After |
|---|---|---|
| Geodesic distance from the clean signal | 766.8 | 1.1 (−99.9%) |
| SNR | 0.7 dB | 21.4 dB |
| SSIM | −0.005 | 0.99 |

## Repository contents

| File | Description |
|---|---|
| `main.py` | Training entry point for the diffusion model |
| `spd_diffusion.py` | Forward/reverse diffusion process on the SPD manifold |
| `spd_functions.py` | Riemannian operations: log/exp maps, geodesic distance |
| `spd_unet.py` | UNet with the `SPDTransform` and `SPDRectified` layers |
| `artefacts.py` | Physiological artifact models (EOG/EMG/ECG) used as realistic noise |
| `signal_functions.py` | Signal preprocessing and covariance estimation |
| `dataloader.py` | Dataset loading and batching |
| `eval.py` | Intrinsic evaluation: geodesic distance, SNR, SSIM |
| `main_classificator.py` | Downstream classifier used for extrinsic evaluation |
| `dataloader_classificator.py` | Data loading for the downstream classifier |
| `eval_classificator.py` | Evaluation of the classifier on denoised data |
| `plotter.py` | Figures and result plots |
| `pathinator.py` | Path and experiment-directory helpers |

## Stack

PyTorch · Riemannian geometry on SPD matrices · diffusion models · tangent-space SVM
