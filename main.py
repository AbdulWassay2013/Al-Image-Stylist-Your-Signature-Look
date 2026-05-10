import time, requests
from config import HF_API_KEY
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
from colorama import Fore, Style

MODELS = [
    "ByteDance/SDXL-Lightning",
    "black-forest-labs/FLUX.1-dev",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "nmequalmn/signature-16",
]

HEADERS = {"Authorization": f"Bearer {HF_API_KEY}", "Accept": "image/png"}


def generate(prompt):
    for model in MODELS:
        url = f"https://router.huggingface.co/hf-inference/models/{model}"
        for i in range(4):
            r = requests.post(
                url, headers=HEADERS, json={"inputs": prompt}, timeout=120
            )
            ct = (r.headers.get("content-type") or "").lower()
            if r.status_code == 503:
                time.sleep(int(r.json().get("estimated_time", 5)) + 1)
                continue
            if r.status_code == 200 and "json" not in ct:
                return Image.open(BytesIO(r.content)).convert("RGB")
            break
    raise Exception("Image generation Failed")


def process(img):
    img = ImageEnhance.Brightness(img).enhance(1.2)
    img = ImageEnhance.Contrast(img).enhance(1.3)
    return img.filter(ImageFilter.GaussianBlur(2))


def main():
    print("Type exit to quit\n")
    while True:
        prompt = input(Fore.YELLOW + "Enter Your Prompt: ")
        if prompt.lower() == "exit":
            break
        try:
            img = process(generate(prompt))
            img.show()
            if input("Save? (y/n)").lower() == "y":
                name = input(Fore.CYAN + "filename: ")
                img.save(f"{Fore.MAGENTA}{name}.png")
        except Exception as e:
            print(Fore.RED + "Error: " + str(e))


main()
