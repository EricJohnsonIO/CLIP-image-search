import os
from PIL import Image
import torchvision.datasets

import random
import json
import torch

from src.index import build_index
from src.model import CLIPEmbedding
from config.settings import settings

import shutil

SEED = 314


SUBSET_IMAGES_NUM = 1000

def reset_assets():
    print(os.getcwd())
    shutil.rmtree(settings.SUBSET_IMAGES_DUMMY, ignore_errors=True)
    for file in [settings.SUBSET_EMBEDDINGS, settings.ASSETS_INDEXES]:
        if os.path.exists(file):
            os.remove(file)

def create_subset():
    os.makedirs(settings.SUBSET_IMAGES_DUMMY,exist_ok=True)



    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPEmbedding(device)
    raw_dataset = torchvision.datasets.STL10(root=settings.DATASET_DIR, split="unlabeled", download=False, transform=None)

    clip_dataset = torchvision.datasets.STL10(root=settings.DATASET_DIR, split="unlabeled", download=False, transform=model.preprocess)

    random.seed(SEED)
    indexes = random.sample(range(len(clip_dataset)), SUBSET_IMAGES_NUM)

    with open(settings.ASSETS_INDEXES, "w") as f:
        json.dump(indexes, f)

    subset = torch.utils.data.Subset(clip_dataset, indexes)


    for i, idx in enumerate(indexes):
        img, _ = raw_dataset[idx]
        img.save(os.path.join(settings.SUBSET_IMAGES_DUMMY, str(i) + ".png"))
    subset = torchvision.datasets.ImageFolder(root=settings.SUBSET_IMAGES_DIR, transform=model.preprocess)
    all_embeddings = build_index(model, device, subset)
    torch.save(all_embeddings, settings.SUBSET_EMBEDDINGS)

if __name__ == "__main__":
    reset_assets()
    create_subset()




