
from tqdm import tqdm
import torch
import torchvision.datasets


import os

from config.settings import settings


#EMBEDDING_PATH = "../embeddings/stl10_embeddings.pt"
#EMBEDDING_PATH_SUBSET = "../assets/stl10_subset_embeddings.pt"
def build_index(model,device, dataset):
    # Streamlit plays bad with multiple proccess on mac, I could decouple the UI, but its a lot of work for little gain
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)
    all_embeddings = torch.empty(len(dataset), model.dim, device=device)
    with torch.inference_mode():
        start = 0
        for tensor_batch,_ in tqdm(loader, desc='Building index'):
            tensor_batch = tensor_batch.to(device)
            #print("batch device before:", images.device)
            emb = model.encode_image_tensor(tensor_batch)
            end = start + emb.size(0)
            all_embeddings[start:end] = emb
            start = end

    return all_embeddings


def load_or_build_index(model,device, use_subset):
    if use_subset:
        print("Using subset")
        return torch.load(settings.SUBSET_EMBEDDINGS)

    if os.path.exists(settings.DATASET_EMBEDDINGS):
        print("exists and not using subset")
        return torch.load(settings.DATASET_EMBEDDINGS)
    else:
        print("doesnt exists and not using subset")
        dataset = torchvision.datasets.STL10(root='../datasets', split="unlabeled", transform=model.preprocess,
                                             download=True)
        all_embeddings = build_index(model,device,dataset)
        torch.save(all_embeddings, settings.DATASET_EMBEDDINGS)
        return all_embeddings

