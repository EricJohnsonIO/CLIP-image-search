
from tqdm import tqdm
import torch
import torchvision.datasets


import os

from config.settings import settings



def build_index(model,device: torch.device, dataset: torch.utils.data.Dataset) -> torch.Tensor:
    """
    Build Embeddings for entire dataset
    :param model: model that has an encode_image_tensor method
    :param device: Torch device
    :param dataset: tensor dataset
    :return: Tensor shape (N,D) containing all embeddings
    """

    # Streamlit(UI) + Mac(spawn) causes the Dataloader workers to re-run UI causing crashes
    # Using num_workers = 0 avoids this, in a real world setup this would be an offline script
    # but for demo purposes it's kept here for ease of use in a demo.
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


def load_or_build_index(model,device: torch.device, use_subset: bool) -> torch.Tensor:
    """
    Load precomputed embeddings or build them if they do not exist
    :param model: model that has an encode_image_tensor method
    :param device: Torch device
    :param use_subset: boolean indicating whether to use asset subset or not
    :return: Tensor shape (N,D) containing all embeddings
    """
    if use_subset:
        return torch.load(settings.SUBSET_EMBEDDINGS)
    if os.path.exists(settings.DATASET_EMBEDDINGS):
        return torch.load(settings.DATASET_EMBEDDINGS)
    else:
        dataset = torchvision.datasets.STL10(root=settings.DATASET_DIR, split="unlabeled", transform=model.preprocess,
                                             download=True)
        all_embeddings = build_index(model,device,dataset)
        torch.save(all_embeddings, settings.DATASET_EMBEDDINGS)
        return all_embeddings

