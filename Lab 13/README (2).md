# Lab 13: Vision Transformer (ViT) vs. CNN

**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**
COMSATS University Islamabad | Deep Learning & Computer Vision Laboratory

## Files

| File | What it contains |
|------|------------------|
| `Lab13_ViT_vs_CNN.ipynb` | Google Colab notebook for Part 1 (code and empirical comparison) |
| `Lab13_Report_Answers.docx` | Report: results table template, Part 2 analytical trace, Part 3 viva answers |
| `README.md` | This file |

## Personalization

Registration number ends in `002`. The only non-zero digit is 2, and the lab rule says to replace 0 with 3, so:

- d1 = 3, d2 = 2
- random_seed = (d1 × 10) + d2 = **32**

To use different digits, edit the two lines at the top of Section 0 in the notebook (`d1`, `d2`). The seed updates automatically.

## How to run the notebook

1. Open [colab.research.google.com](https://colab.research.google.com) and choose **File → Upload notebook**, then select `Lab13_ViT_vs_CNN.ipynb`.
2. (Recommended) **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. CIFAR-10 downloads automatically. Total runtime is a few minutes on GPU.
4. Section 9 prints the required results table. Copy those numbers into the table in the Word report.

## What the notebook does

1. Sets d1, d2 and the seed (32), and fixes all random generators.
2. Builds a 4-class CIFAR-10 subset (Airplane, Automobile, Bird, Cat): 2,000 train (500 per class) and 500 test (125 per class).
3. Builds the corrupted test set: every test image is cut into a 4 × 4 grid (16 blocks of 8 × 8 pixels) and the blocks are randomly permuted.
4. **Model A (CNN):** 3 × (Conv2D → ReLU → MaxPool) with 16, 32 and 64 channels, then a linear head.
5. **Model B (Mini-ViT):** 4 × 4 patches (64 tokens), D = 32, 2 encoder blocks, 2 heads, `[CLS]` token, learnable positional embeddings.
6. Trains both for 10 epochs (Adam, lr = 1e-3, batch size 64) and records parameters and training time.
7. Evaluates both on the original and the patch-shuffled test sets, then prints the results table and plots.
8. Extra: repeats the shuffle with 5 different seeds for a steadier comparison.

## What the report contains

- **Part 1 table:** blank, to be filled from your notebook run.
- **Part 2:** worked by hand in terms of d1 and d2, then with d1 = 3, d2 = 2 (patch embeddings, Z0, scaled attention scores, positional swap analysis). Copy the working onto paper, as the lab requires handwritten steps.
- **Part 3:** short answers to the four viva questions (inductive bias, small-data bottleneck, no positional embeddings, quadratic scaling).

## Notes

- Part 2 is a separate toy calculation and does not use any number from the notebook. Only d1 and d2 are shared.
- Accuracy and timing differ slightly between runs, GPUs and CPUs. Write your conclusion from your own table, especially for viva question 1.
- The front page of the report has a placeholder for the COMSATS logo; insert it before submitting.

## Requirements

Python 3, PyTorch, torchvision, NumPy, pandas, matplotlib. All are preinstalled on Google Colab.
