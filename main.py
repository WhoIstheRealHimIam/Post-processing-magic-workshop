from diffusers import StableDiffusionPipeline
import torch
from PIL import Image, ImageEnhance, ImageFilter


pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32)

pipe = pipe.to("cpu")


def generate_image(prompt):
    return pipe(prompt).images[0]


def post_process(image):
    enchancer = ImageEnhance.Brightness(image)
    image = enchancer.enhance(1.2)
    enchancer = ImageEnhance.Contrast(image)
    image = enchancer.enhance(1.3)
    image = image.filter(ImageFilter.GaussianBlur(2))
    return image

prompt = input("Enter a description: ")
img = generate_image(prompt)
img = post_process(img)
img.show()
