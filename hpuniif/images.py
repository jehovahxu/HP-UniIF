from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def index(folder):
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in files:
                raise ValueError(f"Duplicate stem in {folder}: {path.stem}")
            files[path.stem] = path
    return files


def pairs(first, second):
    if first.is_file() and second.is_file():
        return [(first, second)]
    if not first.is_dir() or not second.is_dir():
        raise ValueError("Provide two existing files or two directories.")
    left, right = index(first), index(second)
    if not left or left.keys() != right.keys():
        unmatched = sorted(left.keys() ^ right.keys())
        raise ValueError(
            f"Expected matching, nonempty folders. Unmatched stems: {unmatched[:5]}"
        )
    return [(path, right[key]) for key, path in left.items()]


def read(path):
    with Image.open(path) as image:
        return pil_to_tensor(image.convert("RGB")).float().div_(255)
