
from tqdm import tqdm
import torch
import torchvision.datasets

import torch.nn.functional as F

import os


EMBEDDING_PATH = "../embeddings/stl10_embeddings.pt"
EMBEDDING_PATH_SUBSET = "../assets/stl10_subset_embeddings.pt"
def build_index(model,device, dataset):
    # Streamlit plays bad with multiple proccess on mac, I could decouple the UI, but its a lot of work for little gain
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)
    all_embeddings = torch.empty(len(dataset), model.dim, device=device)
    with torch.inference_mode():
        start = 0
        for images,_ in tqdm(loader, desc='Building index'):
            images = images.to(device)
            #print("batch device before:", images.device)
            emb = model.model.encode_image(images)
            emb = F.normalize(emb, p=2, dim=1)
            end = start + emb.size(0)
            all_embeddings[start:end] = emb
            start = end
            #print("batch device before:", images.device)
            #all_embeddings.append(emb.cpu())
    #all_embeddings = torch.cat(all_embeddings,dim=0)

    print(all_embeddings.shape) # should be (lendataset,
    return all_embeddings


def load_or_build_index(model,device, use_subset):
    print("Building index")
    print("Using subset: {}".format(use_subset))
    if use_subset:
        print("Using subset")
        return torch.load(EMBEDDING_PATH_SUBSET)

    if os.path.exists(EMBEDDING_PATH):
        print("exists and not using subset")
        return torch.load(EMBEDDING_PATH)
    else:
        print("doesnt exists and not using subset")
        dataset = torchvision.datasets.STL10(root='../datasets', split="unlabeled", transform=model.preprocess,
                                             download=True)
        all_embeddings = build_index(model,device,dataset)
        torch.save(all_embeddings, EMBEDDING_PATH)
        return all_embeddings

