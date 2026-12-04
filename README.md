# Brushstroke or Algorithm?
### Teaching a neural network to tell human art from AI art

People are no longer able differentiate human paintings from AI-generated ones. In one study, participants were only able to guess which are which about **54%** of the time (Silva et al., 2024). That leads to artists being falsely accused of using AI, and AI images being sold as hand-made work.

In this project, I trained deep learning models to classify a painting as **human-made or AI-generated**, and then asked:

> **Does the model still work on images from an AI tool it has never seen?**

*Individual deep learning project for MGSC 673: Introduction to AI and Deep Learning at McGill University (Desautels Faculty of Management).*

---

## Key findings

| | Result |
|---|---|
| **Best model** | Fine-tuned ResNet-50, **99.4% test accuracy**, with only **0.85%** of human art wrongly called AI |
| **Seen AI tool** (Stable Diffusion) | Over **99%** of AI images caught |
| **Unseen AI tool** (Latent Diffusion) | Only about **4%** caught |
| **Newer AI tool** (my own generated paintings) | Only **2 of 8** caught |

**The main lesson:** a detector trained on one AI tool can catch that tool almost perfectly, yet miss about 90% of images from a different tool. It learns one tool's "fingerprints" rather than general signs of AI art, so real-world detectors would need training on many AI tools and regular updates.

![Seen vs unseen AI tool](images/seen_vs_unseen.png)

---

## Data

**[AI-ArtBench](https://www.kaggle.com/datasets/ravidussilva/real-ai-art)** (Kaggle, MIT licence): 185,015 paintings in 10 art styles.

| Source | Images |
|---|---|
| Human-made (from ArtBench) | 60,000 |
| Stable Diffusion | 62,923 |
| Latent Diffusion | 62,092 |

I used a balanced sample: **16,000 training / 4,000 validation / 4,000 test** images (human vs Stable Diffusion), plus **2,000 Latent Diffusion** images kept aside as the "unseen AI tool" test. All images were resized to 128×128.

---

## Models

I built four models in PyTorch, each a step up from the last:

| Model | Idea | Test accuracy |
|---|---|---|
| Fully connected network | Baseline that ignores image structure | 90.3% |
| My own CNN | 4 convolution blocks (conv → batch norm → ReLU → max pool) | 98.9% |
| ResNet-50, frozen | Transfer learning: only a new final layer trained | 97.9% |
| **ResNet-50, fine-tuned** | Transfer learning: last block retrained on paintings | **99.4%** |

![CNN architecture](images/cnn_architecture.png)

I also ran experiments on the CNN, changing one setting at a time: learning rate, optimizer (Adam vs SGD), batch size, dropout, number and size of filters, and data augmentation.

---

## Investigating a shortcut

Stable Diffusion images start at 768×768, while the others start at 256×256, so the models might have been spotting *how much an image was shrunk* rather than real signs of AI. I tested this by resizing all images the same way and retraining. Detection of the unseen tool rose 2–4×, so size was partly a shortcut, but the models still missed about 90% of unseen-tool images.

---

## Ethical considerations

- **False accusations** can hurt artists' reputation and income, so I tracked the false positive rate and tested higher decision thresholds.
- A model's output is a **probability, not proof**, so real use needs human review and a way to appeal.
- **99% accuracy can be misleading** if the model fails on new AI tools.
- The human art mainly covers **well-known Western styles plus Ukiyo-e**, so the model may be less fair to other traditions.

---

## How to run

1. Open `ai_art_detector.ipynb` in **Google Colab**.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**. The dataset downloads automatically from Kaggle with `kagglehub` (Step 2).
4. At "Test 5", you can upload your own images to test the model.

The full run takes about 1.5–2 hours on a T4 GPU.

**Main libraries:** PyTorch, torchvision, scikit-learn, pandas, NumPy, Matplotlib, Pillow, kagglehub.

---

## Repository structure

```
├── ai_art_detector.ipynb   # Full notebook: data checks, models, experiments, analysis
├── images/                 # Key figures from the notebook
├── requirements.txt
├── LICENSE
└── README.md
```

---

## License

The code in this repository is released under the [MIT License](LICENSE). The paintings shown in the notebook outputs and in `images/` come from the [AI-ArtBench](https://www.kaggle.com/datasets/ravidussilva/real-ai-art) dataset or were generated for testing, and remain the property of their original owners.

---

## References

- Silva, R. et al. (2024). *ArtBrain: An explainable end-to-end toolkit for classification and attribution of AI-generated art and style.* arXiv:2412.01512.
- Liao, P., Li, X., Liu, X., & Keutzer, K. (2022). *The ArtBench dataset: Benchmarking generative models with artworks.* arXiv:2206.11404.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition.* CVPR.

## Use of AI

I used Claude, an AI assistant by Anthropic, to help plan the project, write and debug the notebook code, interpret the results, and draft and edit the written explanations. I ran all the experiments myself in Google Colab, checked every result against the notebook outputs, and reviewed and edited all content.
