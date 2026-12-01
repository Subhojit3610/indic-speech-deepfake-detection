# Indic Speech Deepfake Detection

Detecting **AI-generated (text-to-speech) audio** versus real human speech across **16 Indian languages** by fine-tuning **DistilHuBERT**, a compact self-supervised speech model.

**Result: ROC-AUC 0.99999 on the competition's private test set, ranked 7th of 201 teams.**

A follow-up analysis ([Is the score real?](#is-the-score-real)) checks what is behind this score. On a held-out split of the training data the model holds up, but the dataset is easy, simple features already separate most clips, and the model fails under mild background noise.

| | |
|---|---|
| Task | Binary classification: predict the probability that a clip is synthetic |
| Languages | Assamese, Bengali, Bodo, Dogri, English, Gujarati, Hindi, Kannada, Malayalam, Manipuri, Marathi, Nepali, Odia, Sanskrit, Tamil, Telugu |
| Data | Provided by the competition: 31,102 labelled training clips and 2,635 unlabelled test clips, about 63 hours of audio ([public copy on Hugging Face](https://huggingface.co/datasets/SherryT997/IndicTTS-Deepfake-Challenge-Data)) |
| Model | DistilHuBERT (`ntu-spml/distilhubert`) with a classification head |
| Metric | ROC-AUC, scored by Kaggle on a public and a private test split |
| Result | **0.99999 private / 1.00000 public** (7th of 201 teams); validation ROC-AUC 0.999 |

## Why this matters

Modern TTS systems produce speech that is hard to tell from a real voice, which enables voice fraud and misinformation. Detection is harder still for Indian languages, where training data is scarce. This project was an IIT Madras course competition on Kaggle, run over a few days (8–11 March 2025) with limited free GPU time. Teams received labelled training audio and submitted predictions for unlabelled test clips; the final ranking used a private test split that stayed hidden until the end.

## Approach

1. **Language-balanced sampling.** To fit the GPU budget, 45% of the clips were taken from each language separately (13,993 of 31,102), so all 16 languages stay represented.
2. **Fixed-length audio.** Every clip is trimmed or zero-padded to **1.5 seconds** (24,000 samples at 16 kHz) and normalised to zero mean and unit variance.
3. **Fine-tuning DistilHuBERT.** The convolutional feature encoder is frozen, and the transformer layers and a two-class head are trained for 5 epochs (fp16, gradient checkpointing, learning rate 1e-4 with warm-up). 10% of the sample is held out for validation.
4. **Prediction.** Each test clip is scored at full length, and the softmax probability of the synthetic class is submitted.
5. **Combining runs.** For the final submission, models trained on different fractions of the data were combined with a weighted average of their predicted probabilities.

![Training curves](images/training_curves.png)

Validation ROC-AUC rose from 0.962 to 0.999 during training, and F1 reached about 0.99.

## Is the score real?

A near-perfect leaderboard score raises an obvious question: is the model detecting synthetic speech, or something simpler? The competition's test labels are hidden, so this can't be answered on the test set. [`speech_deepfake_analysis.ipynb`](notebooks/speech_deepfake_analysis.ipynb) therefore builds its own held-out set from the labelled training data, retrains the same model, and tests it against baselines, per language and under degraded audio.

**Setup.** Before anything else, 10% of each language's training clips (3,113) are held out, grouped by sentence text so that no sentence appears in both training and evaluation. The model is trained on a random 45% sample per language (12,596 train / 1,400 validation) with the competition settings, and the best checkpoint by validation ROC-AUC is reloaded.

**Results on the held-out set** (EER = equal error rate, the standard metric in spoofing detection; lower is better)

| Method | ROC-AUC | EER | Errors (of 3,113) |
|---|---|---|---|
| DistilHuBERT, full clip | **0.9999** | 0.45% | 19 |
| DistilHuBERT, average of 1.5 s windows | 0.9992 | 1.19% | 29 |
| Log-mel statistics + logistic regression | 0.9854 | 5.40% | 164 |
| Shortcut features only (length, silence, loudness, sample rate) | 0.9331 | 16.16% | 499 |

**Findings**
- **The model learned something real, but the task is easy.** A simple log-mel baseline already reaches 0.985. Seven crude features (peak level, loudness, silence, length) reach 0.933 together, although none is strong on its own (best: peak level, 0.71), so real and synthetic clips differ in recording level. Length and sample rate carry no signal: every clip is 44.1 kHz and the length distributions overlap.
- **Scoring the whole clip beats averaging 1.5 s windows,** even though training used 1.5 s clips. Windows were tried to match training more closely, but they did worse on the held-out set and on the private test set (table below).
- **Per language,** DistilHuBERT has 0% EER in 10 of 16 languages; the hardest are Odia (2.7%) and Gujarati (2.6%). The log-mel baseline struggles most on Manipuri (18.0%) and Gujarati (10.8%).
- **It is not robust to noise.** Light white noise at 20 dB SNR drops ROC-AUC from 0.999 to 0.725. With 8 kHz phone-quality audio, ranking mostly holds (0.978), but accuracy falls to 0.73 because the scores shift and the 0.5 threshold no longer fits. MP3 at 32 kbit/s costs little (0.988). These tests used window scoring.
- **Most errors are real speech flagged as synthetic** (23 of 29), concentrated in Odia (8) and Gujarati (6). The most confident mistake goes the other way: a synthetic English clip that sounds slow and machine-like when listened to was scored 99.9% real. The model relies on cues other than the ones a listener hears.

![Shortcut features](images/shortcut_features.png)

![Per-language EER](images/per_language_eer.png)

![Robustness](images/robustness.png)

**Back on the competition's test set.** The retrained single model was also scored on Kaggle ([`speech_deepfake_test_scoring.ipynb`](notebooks/speech_deepfake_test_scoring.ipynb) reuses the saved model, so nothing is retrained):

| Model | Private | Public |
|---|---|---|
| Competition entry (blend of several runs) | 0.99999 | 1.00000 |
| Single model, full clip | 0.99525 | 0.99479 |
| Single model, average of 1.5 s windows | 0.98871 | 0.98754 |

The test clips match the training data in length and format (all 44.1 kHz, median 6.3 s), so neither explains why the test score (0.9953) is below the held-out score (0.9999). One possible reason is speakers or TTS systems in the test set that are not in the held-out split. The competition blend's extra margin most likely comes from combining several runs; the blend was not re-run here.

**Conclusion.** The detector works on this dataset, but it would not be reliable on real-world audio such as noisy phone calls. Training with noise and codec augmentation, and testing on other TTS systems, are the next steps.

## Dataset

The competition data is also publicly available on Hugging Face: [SherryT997/IndicTTS-Deepfake-Challenge-Data](https://huggingface.co/datasets/SherryT997/IndicTTS-Deepfake-Challenge-Data) (31,102 training clips with labels, 2,635 test clips without labels, about 18 GB).

```python
from datasets import load_dataset
dataset = load_dataset("SherryT997/IndicTTS-Deepfake-Challenge-Data")
```

## Repository structure

```
indic-speech-deepfake-detection/
├── notebooks/
│   ├── indic_speech_deepfake_detection.ipynb   # competition run (private ROC-AUC 0.99999)
│   ├── speech_deepfake_analysis.ipynb          # held-out evaluation, baselines, per language, robustness
│   └── speech_deepfake_test_scoring.ipynb      # competition test set: full clip vs windows
├── images/                                     # charts used in this README
├── requirements.txt
└── README.md
```

All notebooks load the data from Hugging Face and were run on a free T4 GPU. The competition notebook's training takes about 30 minutes and the analysis notebook's about 9 minutes. The MP3 robustness test needs `ffmpeg`.

## Limitations and next steps

- Not robust to background noise (ROC-AUC 0.725 at 20 dB SNR); noise and codec augmentation during training is the main fix.
- Phone-quality audio shifts the scores, so the decision threshold would need recalibration.
- Tested on one dataset only; unseen TTS systems and real-world recordings have not been tested.
- The gap between the held-out score (0.9999) and the test score (0.9953) is not explained.

## Tech stack

Python, PyTorch, Hugging Face Transformers, Datasets and Evaluate, DistilHuBERT, scikit-learn, librosa, NumPy, pandas, Matplotlib
