<div align="center">

# Signature-Keyed Gerchberg–Saxton Image Encryption

### CNN-Based Authorized and Unauthorized Identity Classification

**A research implementation combining phase retrieval, signature-derived keying, image reconstruction and deep learning.**

![Python](https://img.shields.io/badge/Python-Scientific_Computing-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![FFT](https://img.shields.io/badge/Signal_Processing-FFT%2FIFFT-126782)
![MobileNetV2](https://img.shields.io/badge/Deep_Learning-MobileNetV2-FF6F00)
![Research](https://img.shields.io/badge/Project-Academic_Research-475569)

**Shriman Bhagat** · The LNM Institute of Information Technology, Jaipur  
Under the guidance of **Dr. Gaurav Verma** · November 2026

[Overview](#overview) · [Architecture](#system-architecture) · [Mathematics](#encryption-and-reconstruction) · [Results](#experimental-results) · [Reproduction](#getting-started)

</div>

---

## At a glance

| **82.24%** | **41.39 dB** | **0.99958** | **7.99157 / 8** |
|:---:|:---:|:---:|:---:|
| Authorized test accuracy | Correct-key PSNR | Correct-key correlation | Mean phase entropy (bits) |

> **Research question:** Can a face image be transformed into a noise-like phase representation, reconstructed reliably with a pre-shared signature, and classified by identity at the authorized receiver while limiting recognition under an incorrect key?

This repository investigates that question using the Gerchberg–Saxton (GS) algorithm, signature-derived amplitude constraints, deterministic phase masking and CNN-based identity classification.

**Research disclaimer:** This is an experimental optical-inspired image transformation, not a production-grade cryptosystem. High entropy, low wrong-key correlation and low classifier accuracy do not establish cryptographic security.

## Table of contents

- [Overview](#overview)
- [Objectives and contributions](#objectives-and-contributions)
- [System architecture](#system-architecture)
- [Encryption and reconstruction](#encryption-and-reconstruction)
- [Dataset and evaluation protocol](#dataset-and-evaluation-protocol)
- [CNN architectures](#cnn-architectures)
- [Experimental results](#experimental-results)
- [Evaluation metrics](#evaluation-metrics)
- [Getting started](#getting-started)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Security model and limitations](#security-model-and-limitations)
- [Future work](#future-work)
- [References](#references)
- [Acknowledgments and citation](#acknowledgments-and-citation)

## Overview

Protecting an image and protecting the information inferred from it are related but different problems. An image may appear visually unintelligible while retaining features that a machine-learning model can exploit. Conversely, a high-quality reconstruction does not guarantee correct classification.

This project combines two stages:

1. **Signal processing:** GS iteratively enforces amplitude constraints in the spatial and Fourier domains. A signature supplies both a spatial amplitude constraint and the seed for a deterministic phase mask. The final masked phase is transmitted as a quantized grayscale PNG.
2. **Machine learning:** CNNs evaluate whether the resulting receiver-side representations retain identity information. The authorized classifier receives the recovered magnitude produced by the genuine signature; the revised unauthorized protocol uses genuine-key training and incorrect-key testing.

The CNN does **not** encrypt the image. Its purpose is to evaluate identity recognition after the key-dependent GS processing.

## Objectives and contributions

- Design a sender–receiver architecture in which the signature is pre-shared and never transmitted alongside the payload.
- Use the signature in two distinct ways: amplitude constraint and phase-mask derivation.
- Implement iterative GS processing using FFT and IFFT.
- Serialize the masked phase as an 8-bit image and reconstruct it using the genuine key.
- Compare genuine-key and wrong-key reconstructions quantitatively and visually.
- Develop a transfer-learning classifier using MobileNetV2 for 25 face identities.
- Preserve source-level train/validation/test separation across experiments.
- Assess reconstruction fidelity, classification performance and ciphertext statistics separately.
- Identify the limitations of the implemented attack model rather than make unsupported security guarantees.

## System architecture

```mermaid
flowchart TD
    P["Plaintext face image"] --> T["Target amplitude"]
    K["Pre-shared signature (sender)"] --> A["Key amplitude"]
    K --> H["SHA-256 → PRNG → phase mask"]
    T --> GS["600 GS iterations"]
    A --> GS
    GS --> PH["Final GS phase"]
    PH --> MASK["Add mask and wrap phase"]
    H --> MASK
    MASK --> Q["8-bit quantization"]
    Q --> C["Ciphertext PNG — only transmitted payload"]
    C --> RX1["Genuine-key reconstruction"]
    C --> RX2["Incorrect-key reconstruction"]
    K1["Pre-shared genuine signature"] --> RX1
    K2["Incorrect signature"] --> RX2
    RX1 --> M1["Normalized magnitude"]
    RX2 --> M2["Wrong-key representation"]
    M1 --> CNN1["Authorized MobileNetV2"]
    M2 --> CNN2["Unauthorized CNN"]
    CNN1 --> Y1["Predicted identity"]
    CNN2 --> Y2["Predicted identity"]
```

### Sender and receiver responsibilities

| Sender | Transmission channel | Receiver |
|---|---|---|
| Holds original image and secret signature | Carries only quantized masked phase | Holds signature locally |
| Derives amplitude and phase mask | Lossless PNG write/read | Regenerates amplitude and mask |
| Performs GS iterations | Does not carry label or plaintext | Removes mask and reconstructs |
| Wraps and quantizes phase | No simulated channel impairments | Performs identity inference |

The label is available to the training/evaluation pipeline for supervision and scoring, not to the receiver as an inference input. The signature is used before the CNN, not appended to its input channels.

## Encryption and reconstruction

### 1. Signature-derived amplitude constraint

Let the normalized signature image be $K(x,y)\in[0,1]$. Define

$$
A_K(x,y)=\epsilon+(1-\epsilon)K(x,y),\qquad \epsilon=0.05.
$$

The nonzero amplitude floor prevents completely zero-valued spatial constraints.

### 2. Deterministic phase masking

The normalized signature is converted to 8-bit values and hashed using SHA-256. The first eight digest bytes are interpreted as an integer PRNG seed. The seeded generator produces a phase array

$$
\phi_K(x,y)\sim\mathcal U(-\pi,\pi).
$$

```mermaid
flowchart LR
    S["Signature pixels"] --> N["Normalize and convert to 8-bit"]
    N --> H["SHA-256<br/>256-bit digest"]
    H --> SD["First 8 bytes<br/>64-bit seed"]
    SD --> R["Deterministic PRNG"]
    R --> M["Phase mask"]
```

The same preprocessed signature and seed-generation procedure reproduce the same mask at both ends. SHA-256's avalanche property means small input changes can substantially change the digest. The implementation does **not** use all 256 hash bits as its PRNG seed; nor does hashing a signature create 256 bits of secret entropy.

The mask is generated at the required image dimensions. A digest or seed is not itself an image-sized mask.

### 3. Target amplitude and initialization

The plaintext-derived target amplitude $A_T$ is energy-normalized to match the signature amplitude for the FFT convention used:

$$
A_T\leftarrow A_T\sqrt{\frac{N\sum_{x,y}A_K^2(x,y)}{\sum_{u,v}A_T^2(u,v)}}.
$$

Here $N$ is the number of samples. The initial complex spatial field is

$$
U_0=A_K e^{j\phi_0}.
$$

### 4. Gerchberg–Saxton iterations

GS estimates a phase that is compatible with two amplitude constraints. Each iteration performs four operations:

| Step | Equation | Purpose |
|---|---|---|
| Forward FFT | $G_k=\mathcal F\{U_k\}$ | Spatial to Fourier domain |
| Fourier constraint | $G'_k=A_Te^{j\arg(G_k)}$ | Replace amplitude, preserve phase |
| Inverse FFT | $V_k=\mathcal F^{-1}\{G'_k\}$ | Return to spatial domain |
| Spatial constraint | $U_{k+1}=A_Ke^{j\arg(V_k)}$ | Restore signature amplitude |

```mermaid
flowchart LR
    U["Spatial field"] --> F["FFT"]
    F --> FC["Impose target magnitude"]
    FC --> IF["IFFT"]
    IF --> SC["Impose signature magnitude"]
    SC --> U
```

The recorded implementation uses **600 iterations**. FFT and IFFT make it possible to alternate efficiently between the two domains. The key mask is added **after** the GS loop, not at every iteration.

### 5. Phase-only payload

Let $\phi_{GS}=\arg(U_{600})$. The transmitted phase is formed by wrapping the sum of GS phase and key mask:

$$
\phi_C=\operatorname{wrap}_{[-\pi,\pi)}(\phi_{GS}+\phi_K).
$$

Quantize the phase to 256 levels:

$$
Q=\operatorname{round}\left(255\frac{\phi_C+\pi}{2\pi}\right).
$$

Save $Q$ as an 8-bit grayscale PNG. PNG preserves the already-quantized values without further lossy image compression. Neither the original image nor the signature accompanies this payload.

### 6. Receiver-side recovery

Convert the received integer array back into phase:

$$
\phi_{C,rx}=2\pi\frac{Q_{rx}}{255}-\pi.
$$

Regenerate the phase mask using the receiver's signature, subtract it and wrap:

$$
\hat\phi_{GS}=\operatorname{wrap}_{[-\pi,\pi)}(\phi_{C,rx}-\phi_K).
$$

Restore the key-dependent spatial amplitude:

$$
\hat U=A_Ke^{j\hat\phi_{GS}}.
$$

Take the FFT and normalize its magnitude:

$$
\hat G=\mathcal F\{\hat U\},\qquad M=|\hat G|=\sqrt{\Re(\hat G)^2+\Im(\hat G)^2}.
$$

The genuine signature reproduces both required key components. An incorrect signature changes the amplitude and mask, producing a different recovered representation.

### Algorithm summary

```text
ENCRYPT(image, signature):
    derive signature amplitude and deterministic phase mask
    prepare and energy-normalize target amplitude
    initialize complex spatial field
    repeat 600 times:
        Fourier transform
        impose target amplitude while preserving phase
        inverse Fourier transform
        impose signature amplitude while preserving phase
    extract final spatial phase
    add key mask, wrap and quantize
    return 8-bit PNG payload

RECOVER(payload, signature):
    regenerate signature amplitude and phase mask
    convert quantized values to radians
    subtract mask and wrap phase
    restore complex spatial field using signature amplitude
    Fourier transform
    return normalized magnitude representation

CLASSIFY(representation, trained_model):
    apply the model-specific preprocessing
    predict identity probabilities
    return identity with maximum probability
```

## Dataset and evaluation protocol

The experiment is a closed-set identity-classification task with **25 identities and 2,282 original images**.

| Partition | Original images | Purpose |
|---|---:|---|
| Training | 1,586 | Model fitting; augmentation permitted |
| Validation | 330 | Model selection and tuning |
| Test | 366 | Final held-out evaluation |
| **Total** | **2,282** | **25 identities** |

The dataset is intentionally not distributed through this repository at present. Users must obtain suitable image data independently, with appropriate permission, and configure the notebook paths accordingly. Never publish a private signature, sensitive biometric images or locally generated recovered face data without permission.

### Avoiding data leakage

- Split original source images before generating augmented samples.
- Include augmented variants only for training sources.
- Keep validation and test images original and independent of training augmentation.
- Maintain the same identity labels and source partitions for both branches.
- Select checkpoints using validation performance; evaluate the held-out test set after model selection.

### Classification protocols

| Stage | Authorized branch | Revised unauthorized branch |
|---|---|---|
| Training | Genuine-key recovered representation | Genuine-key processed representation |
| Testing | Genuine key | Incorrect key |
| Ground truth | 25 identity labels | Same 25 identity labels |
| Evaluation | Fixed trained model | Fixed trained model |

**Important terminology:** The repository title retains the original ciphertext-only terminology. A strictly ciphertext-only classifier consumes ciphertext without genuine-key preprocessing; this is different from the revised wrong-key testing protocol. The recorded unauthorized result was originally described as ciphertext-only, and its assignment to the revised protocol must be checked against the notebook evaluation logs.

## CNN architectures

### Initial custom CNN

The initial approach used three convolution and max-pooling blocks followed by dropout, flattening, a 256-neuron ReLU dense layer, further dropout and a 25-class Softmax output.

```mermaid
flowchart LR
    I["Image input"] --> C1["Conv + pool"]
    C1 --> C2["Conv + pool"]
    C2 --> C3["Conv + pool"]
    C3 --> D["Dropout + flatten"]
    D --> FC["Dense 256 + ReLU"]
    FC --> D2["Dropout"]
    D2 --> O["Softmax: 25 classes"]
```

This exploratory classifier was not retained as the final authorized model because its shallow feature extractor showed identity prediction errors and limited ability to handle variation in facial appearance.

### Final authorized CNN — MobileNetV2

The selected model uses an ImageNet-pretrained MobileNetV2 backbone with an identity classification head. MobileNetV2 employs inverted residual blocks and depthwise separable convolutions to extract features efficiently.

```mermaid
flowchart LR
    X["Recovered complex representation"] --> M["Magnitude and normalization"]
    M --> RGB["Replicate to 3 channels"]
    RGB --> PRE["Resize and preprocess"]
    PRE --> BB["ImageNet MobileNetV2"]
    BB --> HEAD["Identity classification head"]
    HEAD --> Y["25-class prediction"]
```

**Training stage 1:** Freeze the pretrained backbone and learn the new classification head.

**Training stage 2:** Unfreeze selected layers and fine-tune at a smaller learning rate.

Training-only augmentation, class weighting, early stopping and learning-rate reduction help address generalization and imbalance. The exact hyperparameters and checkpoint choices should be taken from the experiment notebooks rather than inferred from the report.

### Unauthorized classifier

A separate CNN evaluates the unauthorized representation. Under the revised protocol, it is trained with the genuine key and tested with an incorrect key. No model updates occur during testing. The two branches may differ in architecture or training configuration; their comparison therefore does not isolate the causal effect of a key change while holding all other variables fixed.

## Experimental results

### Identity classification

| Metric | Authorized MobileNetV2 | Recorded unauthorized run |
|---|---:|---:|
| Test images | 366 | 366 |
| Accuracy | **82.24%** | **4.92%*** |
| Balanced accuracy | 82.07% | Not reported |
| Macro precision | 84.99% | Not reported |
| Macro recall | 82.07% | Not reported |
| Macro F1-score | 82.34% | Not reported |

```text
Test accuracy (0–100%)

Authorized       █████████████████████████████████  82.24%
Unauthorized*    ██                                  4.92%
Uniform chance   ██                                  4.00%
```

Uniform random guessing yields $1/25=4\%$. The recorded unauthorized run is near this reference, but chance accuracy is not an upper bound on an attacker.

\* The 4.92% figure comes from the recorded unauthorized experiment. The original record labels it ciphertext-only; confirm the specific test input in the notebook before describing it as a verified wrong-key result.

### GS reconstruction and ciphertext statistics

| Metric | Recorded value | Interpretation |
|---|---:|---|
| Correct-key pixel correlation | **0.99958** | Very strong linear similarity |
| Wrong-key pixel correlation | **−0.00038** | Negligible measured linear similarity |
| Correct-key PSNR | **41.39 dB** | Low reconstruction distortion |
| Correct-key SSIM | **0.97362** | High structural similarity |
| Mean final relative RMSE | **0.01144** | Low GS convergence error |
| Mean ciphertext phase entropy | **7.99157 bits** | Close to the 8-bit marginal maximum |
| GS iterations | **600** | Recorded iteration budget |

The GS convergence plots summarize results across 366 original test images. Reconstruction correlation, classification accuracy and phase entropy answer different questions: resemblance, recognition and marginal value distribution respectively.

### Visual analysis and diagnostics

The project report includes the following analyses, which can be reproduced from the experiment workflow when the necessary inputs and logs are available:

| Analysis | What to look for |
|---|---|
| Original / ciphertext / genuine-key / wrong-key images | Noise-like phase and key-dependent recovery |
| Mean correlation versus GS iteration | Increasing reconstruction agreement |
| Relative RMSE versus GS iteration | Reduction in amplitude error |
| Ciphertext phase entropy distribution | Distribution near the 8-bit maximum |
| Frozen-backbone accuracy and loss | Learning of the identity head |
| Fine-tuning accuracy and loss | Adaptation and generalization gap |
| Unauthorized training accuracy and loss | Model behavior before final testing |
| Confusion matrix | Identity-level prediction errors |
| Row-normalized confusion matrix | Class-wise recall independent of support |
| Per-identity accuracy | Variation across enrolled identities |

The plots are not embedded here because their exact repository filenames and availability have not been verified. The report describes a training–validation gap and fluctuating validation performance, so the held-out result is more informative than training accuracy.

## Evaluation metrics

### Reconstruction

- **MSE:** $\frac{1}{N}\sum_i(I_i-\hat I_i)^2$.
- **PSNR:** $10\log_{10}(L^2/\mathrm{MSE})$, with $L$ the data range.
- **Pixel correlation:** Pearson correlation between flattened original and recovered images.
- **SSIM:** Structural similarity measuring luminance, contrast and structure.
- **Relative RMSE:** Normalized reconstruction residual; use the notebook's precise normalization for reproduction.

### Ciphertext statistics

For probabilities $p_q$ derived from the histogram of the 256 quantized phase values,

$$
H(Q)=-\sum_{q:p_q>0}p_q\log_2p_q.
$$

The maximum marginal entropy is $\log_2(256)=8$ bits. High entropy does not establish independence between pixels, secrecy or resistance to attacks.

### Classification

- **Accuracy:** fraction of correctly classified samples.
- **Precision:** $TP/(TP+FP)$ for a class.
- **Recall:** $TP/(TP+FN)$ for a class.
- **F1-score:** $2PR/(P+R)$.
- **Macro metrics:** unweighted average of the per-class scores.
- **Balanced accuracy:** mean per-class recall.

## Getting started

### Prerequisites

- Python 3 and Jupyter Notebook or JupyterLab.
- Scientific computing and image processing dependencies used by the notebooks.
- A compatible deep-learning environment for MobileNetV2 training.
- A GPU is useful for training but not required to understand the GS implementation.
- Locally available, appropriately licensed face data and a reproducible signature image.

### Clone the repository

```bash
git clone https://github.com/Shriman-Bhagat/Signature-Keyed-GS-Image-Encryption-with-CNN-Based-Authorized-and-Ciphertext-Only-Classification.git
cd Signature-Keyed-GS-Image-Encryption-with-CNN-Based-Authorized-and-Ciphertext-Only-Classification
```

Create an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If a dependency manifest is supplied in the repository, install from it. Otherwise, inspect the imports in the notebooks and install compatible versions before running them. A typical starting environment for the described workflow is:

```bash
python -m pip install jupyterlab numpy scipy pillow matplotlib scikit-learn tensorflow
```

This is a suggested starting environment, not a verified lockfile. Additional packages or version constraints may be required by the implementation.

```bash
jupyter lab
```

### Code organization

The implementation is notebook-oriented. Consult the actual repository file listing for the available notebooks, including the final results workflow if present. The logical stages are:

| Component | Responsibility |
|---|---|
| Dataset preparation | Index images, assign source splits and labels, augment training only |
| Key preparation | Normalize signature and derive amplitude and mask |
| GS processing | Run FFT/IFFT iterations and generate the quantized payload |
| Reconstruction | Recover data from genuine or incorrect signature |
| Authorized training | Train and fine-tune MobileNetV2 |
| Unauthorized training/testing | Evaluate the attacker's input representation |
| Results analysis | Compute reconstruction, entropy and classification statistics |

No unverified script paths or model checkpoint names are assumed in this guide.

## Reproducing the experiments

1. Obtain the dataset independently and preserve a consistent mapping of identities to class indices.
2. Configure the notebook input, output and signature paths for your machine.
3. Restore the original source-image split if available; otherwise create and record a new split.
4. Run the GS processing pipeline with the documented 600 iterations and amplitude floor of 0.05.
5. Save the quantized phase as PNG and reconstruct each test sample with genuine and incorrect keys.
6. Compute pixel correlation, PSNR, SSIM, relative RMSE and phase entropy.
7. Generate training representations and training-only augmentations.
8. Train the authorized head with a frozen MobileNetV2 backbone; then fine-tune using the notebook settings.
9. Evaluate the selected model on the original held-out test partition.
10. Run the unauthorized experiment, explicitly documenting whether its inputs are raw ciphertext or wrong-key reconstructions and which key was used during training.
11. Export confusion matrices, training curves, per-class metrics and reconstruction diagnostics.
12. Record package versions, random seeds, model checkpoints, split identifiers and hardware to aid reproducibility.

Reproducing the reported numerical values requires the original dataset, key material, partition, preprocessing configuration, hyperparameters and training randomness. A different dataset or signature can yield different results.

## Security model and limitations

### What the results support

- The genuine signature enables high-fidelity reconstruction under the tested setup.
- The tested wrong signature produces negligible measured pixel correlation with the original.
- Authorized identity recognition is useful on the held-out 25-identity task.
- The recorded unauthorized accuracy is near the uniform guessing reference, subject to protocol verification.

### What the results do not establish

| Limitation | Explanation |
|---|---|
| Formal confidentiality | No security reduction or standard cryptographic proof is provided. |
| Effective key strength | A signature's entropy can be low; SHA-256 and a 64-bit PRNG seed do not guarantee a strong secret. |
| Key reuse | Reusing deterministic phase masks may expose relationships across payloads; this is not analyzed formally. |
| Attack coverage | Only limited learning-based experiments and selected wrong keys were studied. |
| Known/chosen plaintext | Resistance to these attacks has not been established. |
| Authentication | No authenticated-encryption or integrity mechanism is demonstrated. |
| Channel model | PNG write/read is idealized; noise, fading and packet loss were not tested. |
| Biometric reproducibility | Independently acquired signatures may differ; robust key agreement is not implemented. |
| Generalization | Closed-set recognition of 25 identities does not establish open-set or cross-dataset performance. |

Use established authenticated encryption and secure key management for real-world protection of sensitive data. This project is a research prototype and should not be relied upon to protect real biometric information.

## Future work

- Evaluate stronger CNNs, ciphertext-only attackers and independently trained wrong-key attackers.
- Compare correct and wrong keys using the same frozen classifier to isolate the effect of key mismatch.
- Investigate known-plaintext, chosen-plaintext, key-reuse and statistical attacks.
- Analyze controlled signature perturbations, effective key entropy and reproducible biometric key derivation.
- Test realistic channel impairments and introduce integrity verification and error-control mechanisms.
- Explore faster convergence, alternative iteration budgets and computational-cost trade-offs.
- Evaluate larger independent datasets and open-set identity rejection.
- Improve generalization through regularization, data diversity and systematic fine-tuning.

## References

1. R. W. Gerchberg and W. O. Saxton, “A practical algorithm for the determination of phase from image and diffraction plane pictures,” *Optik*, vol. 35, pp. 237–246, 1972.
2. T. Zhao, Q. Ran, L. Yuan, Y. Chi and J. Ma, “Optical image encryption using password key based on phase retrieval algorithm,” *Journal of Modern Optics*, 2015. [DOI](https://doi.org/10.1080/09500340.2015.1101171).
3. T. Zhao, Q. Ran, L. Yuan, Y. Chi and J. Ma, “Image encryption using fingerprint as key based on phase retrieval algorithm and public key cryptography,” *Optics and Lasers in Engineering*, vol. 72, pp. 12–17, 2015.
4. G. Verma, M. Liao, D. Lu, W. He, X. Peng and A. Sinha, “An optical asymmetric encryption scheme with biometric keys,” *Optics and Lasers in Engineering*, vol. 116, pp. 32–40, 2019.
5. K. Subhashini, R. Aarthi Lakshmi, V. Arthi and G. Hemalatha, “Image encryption using convolutional neural network,” *ITM Web of Conferences*, vol. 56, article 05005, 2023. [DOI](https://doi.org/10.1051/itmconf/20235605005).

These references form the theoretical background cited in the project report. Unlike work in which a CNN participates in encryption, this implementation uses GS for the image transformation and CNNs for downstream evaluation.

## Acknowledgments and citation

This mini project was completed by **Shriman Bhagat**, under the guidance of **Dr. Gaurav Verma**, at the Department of Communication and Computer Engineering, The LNM Institute of Information Technology, Jaipur, India.

The project acknowledges prior research on optical phase retrieval, biometric-key image encryption, and the open-source scientific computing and deep learning communities.

If referring to this implementation in academic work, the following repository citation may be used:

```bibtex
@misc{bhagat2026signaturegs,
  author = {Bhagat, Shriman},
  title = {Signature-Keyed Gerchberg--Saxton Image Encryption
           with CNN-Based Authorized and Unauthorized Identity Classification},
  year = {2026},
  howpublished = {GitHub repository},
  url = {https://github.com/Shriman-Bhagat/Signature-Keyed-GS-Image-Encryption-with-CNN-Based-Authorized-and-Ciphertext-Only-Classification}
}
```

Refer to the repository's license, if provided, for reuse terms. No license is granted by this README itself. The dataset is not included.

---

<div align="center">

**Phase retrieval · Signature-derived keying · Deep learning · Identity privacy research**

</div>
