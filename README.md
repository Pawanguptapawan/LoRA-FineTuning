# 🎬 Fine-Tuning Stable Video Diffusion with LoRA

This project explores **parameter-efficient fine-tuning of Stable Video Diffusion (SVD) using LoRA (Low-Rank Adaptation)** on a custom video dataset.

The project focuses on adapting a pretrained video diffusion model to generate short videos while maintaining **visual quality, prompt alignment, and temporal consistency**.

The complete workflow includes:

* Video dataset preparation
* Frame extraction and preprocessing
* VAE latent encoding
* CLIP image embeddings
* Diffusion-based training
* LoRA fine-tuning of the UNet
* Baseline video generation using the pretrained model
* Fine-tuned video generation
* CLIPScore and tLPIPS evaluation
* Interactive inference using Gradio

---

# 📌 Problem Statement

Pretrained video diffusion models are capable of generating high-quality videos, but adapting them to a specific visual style or domain can require substantial computational resources.

Training a video diffusion model from scratch is expensive in terms of:

* GPU memory
* training time
* dataset size
* computational resources

This project investigates whether **LoRA-based fine-tuning** can efficiently adapt a pretrained Stable Video Diffusion model using a relatively small collection of short video clips.

The main objectives are:

1. Prepare a clean video dataset for training.
2. Convert video frames into latent representations.
3. Fine-tune the pretrained SVD UNet using LoRA.
4. Compare the base model against the fine-tuned model.
5. Evaluate generated videos using **CLIPScore** and **tLPIPS**.
6. Provide a simple Gradio interface for inference.

---

# 🏗️ Overall Pipeline

```text
                         TRAINING PIPELINE

Disney Video Dataset
        │
        ▼
   Video Loading
        │
        ▼
   Frame Extraction
        │
        ▼
   Data Preprocessing
        │
        ├── Resize → 256 × 256
        ├── Normalize → [0, 1]
        └── Tensor Conversion
        │
        ▼
      VAE Encoder
        │
        ▼
   Video Latent Representation
        │
        ▼
    Add Gaussian Noise
        │
        ▼
      UNet + LoRA
        │
        ▼
    Noise Prediction
        │
        ▼
    Loss Calculation
        │
        ▼
   Backpropagation
        │
        ▼
   Update LoRA Weights
        │
        └─────────────── Repeat
                         │
                         ▼
                 Fine-Tuned Model
                         │
                         ▼
                  Inference Pipeline
                         │
                         ▼
                    Generated Video
```

---

# 📦 Requirements

The project uses Python and the following libraries.

## Installation

It is recommended to create a virtual environment before installing dependencies.

### Create Virtual Environment

#### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

After activation, the terminal should show:

```text
(venv)
```

### Upgrade pip

```bash
pip install --upgrade pip
```

### Install from requirements.txt

```bash
pip install -r requirements.txt
```

### Manual Installation

```bash
pip install torch torchvision torchaudio
pip install diffusers transformers accelerate peft
pip install pillow numpy opencv-python datasets
pip install git+https://github.com/huggingface/diffusers
pip install gradio
pip install open_clip_torch
pip install lpips
pip install --upgrade certifi
```

---

# 📚 Libraries Used

| Library      | Purpose                                        |
| ------------ | ---------------------------------------------- |
| PyTorch      | Deep learning framework                        |
| TorchVision  | Image processing and transformations           |
| Diffusers    | Diffusion model pipelines and schedulers       |
| Transformers | Vision and transformer-based models            |
| PEFT         | LoRA / parameter-efficient fine-tuning         |
| Accelerate   | Device management and mixed precision          |
| OpenCV       | Video loading and frame extraction             |
| Pillow       | Image processing                               |
| NumPy        | Numerical operations                           |
| Datasets     | Dataset loading and processing                 |
| OpenCLIP     | CLIPScore evaluation                           |
| LPIPS        | Perceptual and temporal consistency evaluation |
| Gradio       | Interactive inference interface                |

---

# 📚 Dataset

The project uses:

```text
Wild-Heart/Disney-VideoGeneration-Dataset
```

from the Hugging Face Hub.

The dataset contains short animated video clips that can be used for training and evaluating video generation models.

### Dataset Processing

The raw videos are converted into a consistent format before being passed to the model.

```text
Raw Video
    ↓
Frame Extraction
    ↓
Frame Validation
    ↓
Resize
    ↓
Normalization
    ↓
Tensor Conversion
    ↓
Training Dataset
```

---

# 🧹 Data Loading and Preprocessing

Video files are loaded frame-by-frame using OpenCV.

```python
cap = cv2.VideoCapture(path)
```

The total number of frames is obtained using:

```python
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
```

A fixed number of frames is sampled uniformly from the video.

For example, if the video contains 100 frames and the model requires 16 frames:

```text
0 ─────────────────────────────────────────── 99
│     │     │     │     │     │     │     │
▼     ▼     ▼     ▼     ▼     ▼     ▼     ▼
Uniformly sampled frames
```

This allows videos with different lengths to be converted into a fixed number of frames.

---

## Frame Validation

Each frame is checked using the return value from OpenCV:

```python
ret, frame = cap.read()
```

Where:

* `ret = True` → frame was successfully read
* `ret = False` → frame could not be read

Corrupted or unreadable frames are skipped.

---

## Color Conversion

OpenCV loads images in BGR format.

The frames are converted to RGB:

```python
frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
```

The conversion is:

```text
BGR
 ↓
RGB
```

This is required because most deep learning image models expect RGB images.

---

## Normalization

Pixel values are converted from:

```text
0 – 255
```

to:

```text
0 – 1
```

using:

```python
frames = frames / 255.0
```

This provides a normalized numerical representation for the neural network.

---

## Tensor Format

The frames initially have the format:

```text
(frames, height, width, channels)
```

For example:

```text
(16, 256, 256, 3)
```

They are rearranged into:

```text
(frames, channels, height, width)
```

Result:

```text
(16, 3, 256, 256)
```

This is the standard PyTorch image tensor format.

---

## Final Dataset Format

Each training sample contains:

```python
{
    "pixel_values": frames,
    "caption": caption
}
```

Where:

* `pixel_values` → preprocessed video frames
* `caption` → textual description associated with the video

---

# 🧠 Stable Video Diffusion

The project uses **Stable Video Diffusion (SVD)** as the base video generation model.

SVD is primarily an **image-to-video** model. Therefore, the complete text-to-video application uses two stages:

```text
User Prompt
     │
     ▼
Stable Diffusion
Text → Image
     │
     ▼
Initial Image
     │
     ▼
Stable Video Diffusion
Image → Video
     │
     ▼
Generated Video
```

The first stage creates an initial image from the text prompt.

The second stage uses that image as conditioning to generate a sequence of video frames.

---

# 🎥 Baseline Generation

Before fine-tuning the model, a baseline is generated using the **pretrained SVD model without LoRA**.

This provides a reference point for evaluating whether fine-tuning improves the generated videos.

```text
User Prompt
     ↓
Stable Diffusion
     ↓
Initial Image
     ↓
Pretrained SVD
     ↓
Baseline Video
```

The baseline videos can then be evaluated using:

```text
CLIPScore
tLPIPS
Human Evaluation
```

The same prompts and evaluation procedure are used for the fine-tuned model.

---

# 🧩 Main Components

The SVD pipeline consists of several important components.

| Component          | Purpose                                                     |
| ------------------ | ----------------------------------------------------------- |
| VAE                | Converts images/video frames between pixel and latent space |
| CLIP Image Encoder | Converts the conditioning image into an embedding           |
| UNet               | Predicts noise during the diffusion process                 |
| Scheduler          | Controls the noise addition and denoising process           |
| Image Processor    | Prepares images for the model                               |
| LoRA               | Provides parameter-efficient adaptation of the UNet         |

---

# 🧬 VAE

The **Variational Autoencoder (VAE)** converts high-dimensional images into a smaller latent representation.

Instead of performing diffusion directly on:

```text
256 × 256 × 3
```

the model operates in a compressed latent space.

Conceptually:

```text
Image
  │
  ▼
VAE Encoder
  │
  ▼
Latent Representation
```

During generation, the process is reversed:

```text
Latent Representation
  │
  ▼
VAE Decoder
  │
  ▼
Image / Video Frame
```

This significantly reduces the computational cost of diffusion.

---

# 🔢 Latent Scaling

After encoding, the latent representation is scaled using the VAE scaling factor:

```python
latents = latents * pipe.vae.config.scaling_factor
```

The scaling factor ensures that the latent values are in the range expected by the diffusion model.

During decoding, the inverse operation is applied:

```python
latents = latents / pipe.vae.config.scaling_factor
```

---

# 🎥 Video Latent Representation

The VAE initially processes video frames individually.

For example:

```text
Batch = 1
Frames = 16
Image = 256 × 256
```

The flattened input can be represented as:

```text
(16, 3, 256, 256)
```

After VAE encoding:

```text
(16, 4, 32, 32)
```

The latent tensor is then reshaped back into a video representation:

```python
latents = latents.view(
    batch_size,
    num_frames,
    4,
    height // 8,
    width // 8
)
```

Result:

```text
(1, 16, 4, 32, 32)
```

The dimensions represent:

```text
Batch
  ↓
Frames
  ↓
Latent Channels
  ↓
Latent Height
  ↓
Latent Width
```

---

# 🖼 CLIP Image Encoder

Stable Video Diffusion uses **image conditioning** rather than directly using a text embedding.

The first frame is resized for the CLIP image encoder:

```python
image_for_clip = F.interpolate(
    first_frames,
    size=(224, 224),
    mode="bilinear"
)
```

The image is then passed through the image encoder:

```python
image_embeddings = pipe.image_encoder(
    image_for_clip
).image_embeds
```

The embedding is reshaped into the expected sequence format:

```python
image_embeddings = image_embeddings.unsqueeze(1)
```

For example:

```text
Before:
(batch, embedding_dim)

After:
(batch, 1, embedding_dim)
```

The resulting embedding provides semantic information about the conditioning image.

---

# 🧠 What is an Embedding?

An embedding is a numerical representation of an input.

For example:

```text
Image
  ↓
CLIP Image Encoder
  ↓
Embedding Vector
```

The embedding contains learned features representing the semantic content of the image.

In this project, CLIP embeddings are used to condition Stable Video Diffusion.

---

# 🔊 Diffusion Process

Diffusion models work by learning how to remove noise from data.

During training:

```text
Clean Latent
     ↓
Add Noise
     ↓
Noisy Latent
     ↓
UNet
     ↓
Predicted Noise
```

The predicted noise is compared against the actual noise that was added.

---

# ⏱ Scheduler

The scheduler controls how noise is introduced and removed during the diffusion process.

The project experiments with:

```text
DDPMScheduler
```

Conceptually:

```text
Clean Data
    ↓
Noise Step 1
    ↓
Noise Step 2
    ↓
...
    ↓
Highly Noisy Data
```

During generation, the process is reversed:

```text
Random Noise
    ↓
Denoising Step 1
    ↓
Denoising Step 2
    ↓
...
    ↓
Clean Latent
```

The UNet predicts the noise while the scheduler determines how the latent representation is updated at each step.

---

# 🔧 LoRA Fine-Tuning

LoRA stands for **Low-Rank Adaptation**.

Instead of updating every parameter of the pretrained UNet, LoRA adds small trainable matrices to selected layers.

Conceptually:

```text
Original UNet Weight
        │
        ├────────────── Frozen
        │
        ▼
      LoRA
   Trainable Weights
        │
        ▼
    Adapted UNet
```

The original model weights remain frozen while only the LoRA parameters are updated.

---

# LoRA Configuration

The configuration used in the project includes:

```python
rank = 4
lora_alpha = 8
initial_lora_weights = "gaussian"
```

The low rank keeps the number of trainable parameters small while allowing the model to adapt to the new dataset.

---

# 🧠 UNet

The UNet is responsible for predicting the noise present in the latent representation.

A simplified structure is:

```text
Input Latents
      │
      ▼
Encoder
      │
      ▼
Bottleneck
      │
      ▼
Temporal / Attention Layers
      │
      ▼
Decoder
      │
      ▼
Noise Prediction
```

Skip connections help preserve useful spatial information between the encoder and decoder.

In video diffusion, temporal components allow the model to learn relationships between frames.

---

# 🔁 Training Pipeline

The complete training process is:

```text
Video Frames
     ↓
Preprocessing
     ↓
VAE Encoding
     ↓
Latent Video
     ↓
Sample Random Noise
     ↓
Add Noise
     ↓
Noisy Latent
     ↓
UNet + LoRA
     ↓
Predict Noise
     ↓
MSE Loss
     ↓
Backpropagation
     ↓
Update LoRA Weights
     ↓
Repeat
```

---

# 📉 Training Objective

The diffusion model learns to predict the noise added to the clean latent representation.

The training loss is:

```text
Loss = MSE(Predicted Noise, Actual Noise)
```

The loss is used to calculate gradients:

```text
Loss
 ↓
Backpropagation
 ↓
Gradients
 ↓
LoRA Weight Update
```

Only the trainable LoRA parameters are updated.

---

# ⚡ Training Efficiency

Video diffusion models are memory intensive. The following techniques are used to reduce computational requirements:

| Technique              | Purpose                                |
| ---------------------- | -------------------------------------- |
| LoRA                   | Reduces number of trainable parameters |
| FP16                   | Reduces memory consumption             |
| Batch Size = 1         | Reduces GPU/MPS memory usage           |
| 256 × 256              | Reduces spatial computation            |
| 16 Frames              | Keeps sequence length manageable       |
| Gradient Checkpointing | Reduces activation memory              |

The configuration is particularly useful when working with limited GPU memory or Apple Silicon MPS.

---

# ⚙️ Training Configuration

Example configuration:

```python
VIDEO_SIZE = 256
NUM_FRAMES = 16
BATCH_SIZE = 1

LORA_RANK = 4
LORA_ALPHA = 8

LEARNING_RATE = 1e-4
NUM_TRAIN_STEPS = 5000

MODEL_DTYPE = torch.float16
```

---

# 🔁 Forward Pass

During each training iteration:

```text
Clean Latents
     ↓
Generate Random Noise
     ↓
Add Noise
     ↓
Noisy Latents
     ↓
UNet + LoRA
     ↓
Predicted Noise
```

The prediction is compared against the known noise.

---

# 💾 Model Saving

After training, the LoRA parameters are saved separately from the original model.

Example:

```python
unet.save_pretrained("lora_unet_weights")
```

The saved LoRA weights can later be loaded into the pretrained SVD model for inference.

This avoids saving a complete copy of the base model.

---

# 🎬 Inference Pipeline

The complete text-to-video application uses two models.

```text
             USER PROMPT
                  │
                  ▼
       ┌─────────────────────┐
       │ Stable Diffusion    │
       │    Text → Image     │
       └─────────────────────┘
                  │
                  ▼
             Initial Image
                  │
                  ▼
       ┌─────────────────────┐
       │ Stable Video        │
       │ Diffusion + LoRA    │
       │    Image → Video    │
       └─────────────────────┘
                  │
                  ▼
          Generated Frames
                  │
                  ▼
             VAE Decoder
                  │
                  ▼
             MP4 Video
```

---

# 🎥 Video Generation

The generated latent representation is passed through the VAE decoder.

```text
Denoised Latents
       ↓
VAE Decoder
       ↓
Video Frames
       ↓
Frame Conversion
       ↓
MP4 Export
```

The generated frames are combined into an MP4 video.

---

# 📊 Evaluation

The generated videos are evaluated using quantitative metrics.

The main metrics are:

* **CLIPScore**
* **tLPIPS**
* qualitative human evaluation

---

# 📈 CLIPScore

CLIPScore evaluates how closely the generated video matches the input prompt.

The evaluation process is:

```text
Generated Video
      ↓
Extract Frames
      ↓
CLIP Image Encoder
      ↓
Image Embeddings

Input Prompt
      ↓
CLIP Text Encoder
      ↓
Text Embedding

Image Embedding + Text Embedding
              ↓
       Cosine Similarity
              ↓
          CLIPScore
```

The text and image embeddings are normalized before calculating similarity.

```python
text_features = text_features / text_features.norm(
    dim=-1,
    keepdim=True
)

image_features = image_features / image_features.norm(
    dim=-1,
    keepdim=True
)
```

Higher CLIPScore generally indicates stronger semantic alignment.

---

# 📉 tLPIPS

Temporal LPIPS measures perceptual differences between consecutive frames.

For consecutive frames:

```text
Frame 1 ─────┐
             │
             ▼
          LPIPS
             │
Frame 2 ─────┘
             │
             ▼
       Perceptual Distance
```

This is repeated across the entire video:

```text
Frame 1 ↔ Frame 2
Frame 2 ↔ Frame 3
Frame 3 ↔ Frame 4
...
Frame N-1 ↔ Frame N
```

The final score is the average temporal perceptual distance.

```text
tLPIPS = mean(
    LPIPS(Frame_t, Frame_t+1)
)
```

Lower values generally indicate greater temporal similarity, although extremely low values can also indicate insufficient motion.

---

# 📊 Evaluation Targets

The initial project targets are:

| Metric    | Target |
| --------- | -----: |
| CLIPScore | ≥ 0.25 |
| tLPIPS    | ≤ 0.30 |

These values are used as project-level targets rather than universal benchmarks.

---

# 🧪 Baseline & Experiments

A pretrained SVD model is evaluated before applying LoRA fine-tuning.

The baseline provides a reference for measuring the effect of fine-tuning.

## Baseline

```text
Prompt
  ↓
Stable Diffusion
  ↓
Initial Image
  ↓
Pretrained SVD
  ↓
Baseline Video
```

## Fine-Tuned Model

```text
Prompt
  ↓
Stable Diffusion
  ↓
Initial Image
  ↓
SVD + LoRA
  ↓
Fine-Tuned Video
```

The two outputs are compared using the same evaluation metrics.

---

# 🔬 Experiments

Several experiments can be performed to study the effect of different training configurations.

## LoRA Rank

```text
Rank 4
Rank 8
Rank 16
```

Higher rank provides more trainable capacity but increases memory and computation.

---

## Training Steps

```text
1,000 steps
3,000 steps
5,000 steps
```

This helps identify whether additional training improves results or leads to diminishing returns.

---

## Caption Quality

Three captioning strategies can be compared:

```text
Automatic captions
       vs
Manual captions
       vs
Hybrid captions
```

Better captions can improve the semantic relationship between training videos and textual descriptions.

---

## Resolution

Experiments can compare:

```text
256 × 256
       vs
512 × 512
```

Higher resolution can provide more visual detail but significantly increases computational requirements.

---

# 📊 Results

Results can be recorded using a table such as:

| Model      | LoRA Rank | Steps | Resolution | CLIPScore | tLPIPS |
| ---------- | --------: | ----: | ---------: | --------: | -----: |
| Base SVD   |         - |     0 |    256×256 |       TBD |    TBD |
| SVD + LoRA |         4 |    1K |    256×256 |       TBD |    TBD |
| SVD + LoRA |         4 |    3K |    256×256 |       TBD |    TBD |
| SVD + LoRA |         4 |    5K |    256×256 |       TBD |    TBD |
| SVD + LoRA |         8 |    5K |    256×256 |       TBD |    TBD |
| SVD + LoRA |        16 |    5K |    256×256 |       TBD |    TBD |

Replace `TBD` with the measured results from the experiments.

---

# 🖥️ Gradio Demo

A lightweight **Gradio interface** is provided for inference.

The interface allows users to:

* enter a text prompt
* generate an initial image
* generate a video
* preview the generated video
* save/download the generated MP4

The inference flow is:

```text
User Prompt
     ↓
Gradio Interface
     ↓
Text-to-Image Model
     ↓
Initial Image
     ↓
SVD + LoRA
     ↓
Generated Video
     ↓
Gradio Video Output
```

Example launch command:

```bash
python app.py
```

---

# 💾 Saving Generated Videos

Generated videos are saved as MP4 files.

A unique filename can be used to prevent previous outputs from being overwritten:

```python
import uuid

output_path = f"videos/video_{uuid.uuid4().hex}.mp4"
```

The generated video can then be displayed in Gradio and made available for download.

---

# 🎯 Success Criteria

The project is considered successful when the following conditions are met:

### 1. Text–Video Alignment

Generated videos should meaningfully correspond to the input prompt.

```text
CLIPScore ≥ 0.25
```

### 2. Temporal Consistency

Generated frames should maintain stable visual content and smooth motion.

```text
tLPIPS ≤ 0.30
```

### 3. Visual Quality

Generated videos should have:

* stable object appearance
* consistent colors
* minimal flickering
* minimal deformation
* reasonable visual detail

### 4. Training Efficiency

The model should be fine-tuned using LoRA without updating the complete pretrained UNet.

### 5. Functional Demo

The Gradio application should successfully:

```text
Accept Prompt
     ↓
Generate Image
     ↓
Generate Video
     ↓
Display Video
     ↓
Save / Download Video
```

---

# 💡 Key Insights

## LoRA Makes Video Fine-Tuning More Practical

Instead of updating the complete SVD model, LoRA updates a small number of additional parameters.

This reduces:

* memory requirements
* training cost
* storage requirements

---

## Caption Quality Matters

The training captions determine how the model associates visual content with textual descriptions.

Poor captions can reduce prompt alignment.

---

## Temporal Consistency is Different from Image Quality

A video can contain high-quality individual frames while still having poor temporal consistency.

For example:

```text
Frame 1 → Good
Frame 2 → Good
Frame 3 → Good
Frame 4 → Good

But:

Frame 1 → Character changes
Frame 2 → Character changes
Frame 3 → Character changes
```

This creates flickering even though individual frames may look good.

Therefore, both spatial quality and temporal consistency must be evaluated.

---

## Resolution vs Computation

Increasing resolution improves the amount of visual information available to the model, but increases memory and computation substantially.

For constrained hardware, 256 × 256 is a practical starting point.

---

# ♻️ Reproducibility & Documentation

The project provides the necessary information to reproduce the training and inference pipeline.

Reproducibility includes:

* dependency installation instructions
* dataset information
* preprocessing steps
* model configuration
* LoRA configuration
* training hyperparameters
* evaluation metrics
* inference instructions

---

# 📁 Suggested Project Structure

```text
project/
│
├── README.md
├── requirements.txt
│
├── dataset/
│   ├── videos/
│   └── captions/
│
├── training/
│   ├── dataset_loader.py
│   └── train.py
│
├── evaluation/
│   ├── clipscore.py
│   └── tlpips.py
│
├── inference/
│   └── generate_video.py
│
├── demo/
│   └── app.py
│
├── models/
│   └── lora_unet_weights/
│
└── outputs/
    └── generated_videos/
```

---

# 🔁 Reproducible Training Configuration

The primary configuration used for the project is:

```text
Video Resolution : 256 × 256
Frames           : 16
Batch Size       : 1
LoRA Rank        : 4
LoRA Alpha       : 8
Learning Rate    : 1e-4
Training Steps   : 1K – 5K
Precision        : FP16
Optimizer        : AdamW
```

For reproducible experiments, keep the random seed fixed:

```python
seed = 42

torch.manual_seed(seed)
np.random.seed(seed)
```

The same seed and configuration should be used when comparing different experiments whenever possible.

---

# ⚠️ Limitations

The current implementation has several limitations:

* Training video diffusion models is computationally expensive.
* 256 × 256 resolution limits fine visual details.
* A small dataset may limit generalization.
* CLIPScore does not fully capture video quality.
* tLPIPS measures temporal perceptual similarity but does not directly measure whether motion is physically realistic.
* SVD is primarily an image-to-video model, so text-to-video generation requires a separate text-to-image stage.
* Results may vary depending on hardware, software versions, random seeds, and model checkpoints.

---

# 🚀 Future Work

Potential improvements include:

* Increase the size and diversity of the training dataset.
* Train at higher resolutions such as 512 × 512.
* Experiment with LoRA ranks 8 and 16.
* Compare SVD with AnimateDiff and other video diffusion architectures.
* Experiment with motion-specific LoRA modules.
* Improve automatic captions using BLIP or newer vision-language models.
* Add FVD and additional video-quality metrics.
* Perform human evaluation with multiple evaluators.
* Add prompt and generation history to the Gradio interface.
* Deploy the demo using Hugging Face Spaces.
* Explore longer video generation and improved temporal coherence.

---

# 📌 Project Summary

This project demonstrates a complete workflow for **parameter-efficient video diffusion fine-tuning**.

```text
                     ┌─────────────────────┐
                     │   Video Dataset     │
                     └──────────┬──────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │   Preprocessing     │
                     └──────────┬──────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │    VAE Encoding     │
                     └──────────┬──────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │  Noisy Latents      │
                     └──────────┬──────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │     UNet + LoRA     │
                     └──────────┬──────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │  Fine-Tuned Model   │
                     └──────────┬──────────┘
                                │
                                ▼
                 ┌─────────────────────────────┐
                 │      Inference Pipeline     │
                 └─────────────┬───────────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │   Generated Video   │
                     └──────────┬──────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
              ┌───────────┐           ┌───────────┐
              │ CLIPScore │           │  tLPIPS   │
              └───────────┘           └───────────┘
```

The project demonstrates how **pretrained video diffusion models can be adapted using LoRA**, reducing the computational cost of fine-tuning while providing a practical pipeline for custom video generation.

---

