"""Made-up pictures."""
from PIL import Image


def picture(path, size=(40, 30), fmt="PNG", color=(30, 60, 220)):
    Image.new("RGB", size, color).save(path, fmt)
    return path


def images_in(message):
    return [b for b in message.content if isinstance(b, dict) and b.get("type") == "image"] \
        if isinstance(message.content, list) else []
