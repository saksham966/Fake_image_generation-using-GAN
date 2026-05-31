# Fake_image_generation-using-GAN
A PyTorch GAN that trains a Generator and Discriminator adversarially to produce synthetic 64×64 RGB images from random noise. Includes a full training loop, checkpoint saving, and sample image export.
PyTorch GAN — README

# Overview
A Generative Adversarial Network (GAN) implemented from scratch in PyTorch. A Generator learns to produce realistic images from random noise; a Discriminator learns to tell real images from fakes. The two train adversarially until the Generator produces convincing output.

# Requirements
torch >= 2.0
torchvision >= 0.15
Pillow >= 9.0
numpy >= 1.23
bashpip install torch torchvision Pillow numpy

# Project Structure
gan_project/
├── gan_training.py       # Main training script
├── data/                 # Training images (ImageFolder format)
│   └── class_name/
│       ├── img001.png
│       └── ...
├── gan_samples/          # Generated image grids (auto-created)
├── gan_checkpoints/      # Model checkpoints (auto-created)
└── README.md

# Architecture
Generator — noise vector → image via MLP
LayerShapeActivationLinear 1100 → 256LeakyReLU + BatchNormLinear 2256 → 512LeakyReLU + BatchNormLinear 3512 → 1024LeakyReLU + BatchNormLinear 41024 → 12288Tanh → [-1, 1]
Discriminator — image → real/fake score via MLP
LayerShapeActivationLinear 112288 → 1024LeakyReLU + Dropout(0.3)Linear 21024 → 512LeakyReLU + Dropout(0.3)Linear 3512 → 256LeakyReLU + Dropout(0.3)Linear 4256 → 1Sigmoid → [0, 1]

# Quick Start
1. Prepare dataset — images in ImageFolder format:
data/your_class/  image1.jpg  image2.jpg  ...
For a quick test, swap ImageFolder with datasets.CIFAR10(root='data/', download=True).
2. Configure hyperparameters at the top of gan_training.py:
pythonZ_DIM         = 100
IMG_SIZE      = 64
BATCH_SIZE    = 64
LEARNING_RATE = 2e-4
NUM_EPOCHS    = 50
3. Train:
bashpython gan_training.py

# Training Loop
Each batch runs two alternating steps:
StepTrainsGoal1DiscriminatorLabel real=1, fake=0 correctly2GeneratorFool D into outputting 1 on fakes
Both use BCE loss. Adam optimiser with betas=(0.5, 0.999).

# Outputs

Samples — gan_samples/epoch.png every 5 epochs (8×8 grid)
Checkpoints — gan_checkpoints/ckpt_epoch_model.pt every 10 epochs

Resume from a checkpoint:
pythonstart_epoch = load_checkpoint("gan_checkpoints/ckpt_epoch_030.pt")

# Common Issues
IssueSymptomFixMode collapseG produces same imageLower LR, add noise to D inputsD loss → 0D wins too fastTrain G more steps per D stepCheckerboard artifactsGrid pattern in outputSwitch to DCGAN (transposed convs)

Suggested Improvements

DCGAN — transposed convolutions instead of MLP for better spatial structure
Spectral Normalisation — stabilises D gradients
Label Smoothing — use 0.9 instead of 1.0 for real labels
WGAN-GP — Wasserstein loss + gradient penalty, eliminates mode collapse
Conditional GAN — class-conditioned generation

