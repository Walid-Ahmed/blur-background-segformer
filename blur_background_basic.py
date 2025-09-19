from transformers import pipeline
from PIL import Image, ImageFilter
import numpy as np
import requests
import torch

# Detect best available device
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Using device: {device}")

# Load the segmentation pipeline
pipe = pipeline("image-segmentation",
                model="mattmdjaga/segformer_b2_clothes",
                device=0 if device != "cpu" else -1)


def blur_background(image: Image.Image, blur_radius: int = 10) -> Image.Image:
    result = pipe(image)

    background_mask = None
    for entry in result:
        if entry["label"] == "Background":
            background_mask = np.array(entry["mask"])
            break

    if background_mask is None:
        return image

    image_np = np.array(image)
    blurred_np = np.array(image.filter(ImageFilter.GaussianBlur(radius=blur_radius)))

    final_image = np.where(background_mask[..., None] == 255,
                           blurred_np, image_np).astype(np.uint8)
    return Image.fromarray(final_image)


if __name__ == "__main__":
    url = "https://plus.unsplash.com/premium_photo-1673210886161-bfcc40f54d1f?w=600"
    img = Image.open(requests.get(url, stream=True).raw)

    result = blur_background(img, blur_radius=15)
    result.save("output_basic.jpg")
    result.show()   # Show the image
    print("Saved output_basic.jpg and displayed the image")
