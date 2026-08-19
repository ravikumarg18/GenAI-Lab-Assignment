# Experiment 08: IMAGE GENERATION APPLICATION USING DIFFUSION MODELS

## 📌 AIM
To implement an image generation application using a pre-trained Diffusion Model (Stable Diffusion) that synthesises images from text prompts.

## 🎯 OBJECTIVE
To understand the working principle of diffusion-based generative models — the forward noising process and the reverse denoising process — and to use them for text-to-image generation.

## 💻 SOFTWARE REQUIREMENTS
- Python 3.9 or above
- diffusers, transformers, torch, accelerate libraries
- Pre-trained model: runwayml/stable-diffusion-v1-5
- GPU-enabled environment (Google Colab with GPU runtime recommended)

## 📖 THEORY
Diffusion models are generative models that learn to reverse a gradual noising process. During training, Gaussian noise is progressively added to real images over many timesteps (forward process) until the image becomes pure noise. The model — typically a U-Net — is trained to predict and remove this noise at each timestep (reverse process).

At inference time, the model starts from pure random noise and iteratively denoises it, step by step, guided by a text prompt encoded via a text encoder (e.g., CLIP), gradually 'sculpting' a coherent image that matches the prompt's description. This is the mechanism behind text-to-image models such as Stable Diffusion, DALL-E 2, and Imagen.

Diffusion models currently produce state-of-the-art image quality and diversity, outperforming earlier GAN-based approaches in many benchmarks, though they can be compared against GAN architectures for speed versus quality trade-offs.

## ⚙️ ALGORITHM
1. Load the pre-trained Stable Diffusion pipeline onto the GPU.
2. Define a descriptive text prompt for the desired image.
3. Set the number of inference (denoising) steps and guidance scale.
4. Run the pipeline: start from random noise and iteratively denoise conditioned on the prompt.
5. Retrieve and save/display the final generated image.
6. Experiment with different prompts and guidance-scale values to observe quality changes.

## 💻 PROGRAM / CODE (`experiment_08.py`)
```python
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

prompt = "A futuristic city skyline at sunset, digital art, highly detailed"

image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

image.save("generated_city.png")
print("Image generated and saved as generated_city.png")

```

## 📥 SAMPLE INPUT
```text
prompt = "A futuristic city skyline at sunset, digital art, highly detailed"
```

## 📤 SAMPLE OUTPUT
```text
Image generated and saved as generated_city.png
(A 512x512 PNG image showing a futuristic city skyline with warm sunset lighting is produced and saved to disk.)
```

## 🏆 RESULT
An image generation application using the Stable Diffusion diffusion model was successfully implemented, generating a realistic image from a given text prompt.
