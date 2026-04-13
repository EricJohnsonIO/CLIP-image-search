import os
from PIL import Image
import torchvision.datasets
from index import EMBEDDING_PATH_SUBSET, build_index
import random
import json
import torch

from index import load_or_build_index
from search import similarity

from model import CLIPEmbedding

import shutil

SUBSET_DIR = "../assets/stl10_subset_images/dummy_class"
SUBSET_EMBEDDINGS = "../assets/stl10_subset_embeddings.pt"
SUBSET_INDEXES = "../assets/indexes.json"
DATASET_PATH = ""
SEED = 314


SUBSET_IMAGES_NUM = 1000

def reset_assets():
    shutil.rmtree(SUBSET_DIR, ignore_errors=True)
    for file in [SUBSET_EMBEDDINGS, SUBSET_INDEXES]:
        if os.path.exists(file):
            os.remove(file)

def create_subset():
    os.makedirs(SUBSET_DIR,exist_ok=True)



    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPEmbedding(device)
    raw_dataset = torchvision.datasets.STL10(root="../datasets", split="unlabeled", download=False, transform=None)

    clip_dataset = torchvision.datasets.STL10(root="../datasets", split="unlabeled", download=False, transform=model.preprocess)

    random.seed(SEED)
    indexes = random.sample(range(len(clip_dataset)), SUBSET_IMAGES_NUM)

    with open(SUBSET_INDEXES, "w") as f:
        json.dump(indexes, f)

    subset = torch.utils.data.Subset(clip_dataset, indexes)


    for i, idx in enumerate(indexes):
        img, _ = raw_dataset[idx]
        img.save(os.path.join(SUBSET_DIR, str(i) + ".png"))
    subset = torchvision.datasets.ImageFolder(root="../assets/stl10_subset_images", transform=model.preprocess)
    all_embeddings = build_index(model, device, subset)
    torch.save(all_embeddings, SUBSET_EMBEDDINGS)





if __name__ == "__main__":
    reset_assets()
    create_subset()




