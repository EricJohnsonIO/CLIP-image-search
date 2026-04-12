
from tqdm import tqdm
import torch
import torchvision.datasets

import torch.nn.functional as F

import os


EMBEDDING_PATH = "./embeddings/stl10_embeddings.pt"
EMBEDDING_DIM = 512
def build_index(model,device):
    dataset = torchvision.datasets.STL10(root='./data', split="unlabeled", transform=model.preprocess, download=True)
    #TEST TODO
    dataset = torch.utils.data.Subset(dataset,range(1000))
    # Streamlit plays bad with multiple proccess on mac, I could decouple the UI, but its a lot of work for little gain
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=False)
    all_embeddings = torch.empty(len(dataset), EMBEDDING_DIM)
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

def similarity(img_embedding, res_embeddings, k):
    print(k)
    print("res shape", res_embeddings.shape) #10000,2048
    print("img shape", img_embedding.shape) #1, 2048
    img_embedding = img_embedding.cpu()
    res_embeddings = res_embeddings.cpu()
    similarities = res_embeddings @ img_embedding.T #10000,1
    print("sim shape", similarities.shape)
    similarities = similarities.squeeze(1) #10000
    print("sim shape", similarities.shape)
    scores, indexes = torch.topk(similarities, k,sorted=True)
    print("scores: ", scores)
    print("indexes: ", indexes)
    return scores, indexes

# def display(scores, indexes, query_image):
#     #display_dataset = torchvision.datasets.CIFAR100(root='./data', train=False, transform=None, download=True)
#     display_dataset = torchvision.datasets.STL10(root='./data', split="unlabeled", download=True)
#
#     k = len(indexes)
#     plt.figure(figsize=(3*(k+1),3))
#
#     query_image = Image.open(query_image).convert('RGB')
#     plt.subplot(1,k+1,1)
#     plt.imshow(query_image)
#     plt.title("Query")
#     plt.axis('off')
#
#     for i, idx in enumerate(indexes):
#         img,label = display_dataset[idx]
#         plt.subplot(1,k+1,i+2)
#         plt.imshow(img.resize((256, 256)))
# #        plt.imshow(img)
#         plt.axis('off')
#         title = f"{label}"
#         if scores is not None:
#             title +=f"\n{scores[i].item():.3f}"
#         plt.title(title)
#     plt.tight_layout()
#     plt.show()




# def search(img_path, k, model, all_embeddings):
#     img_embedding = model.encode_image(img_path)
#     scores, indexes = similarity(img_embedding, all_embeddings, k)
#     print("Displaying")
#     display(scores, indexes, img_path)


def load_or_build_index(model,device):
    if os.path.exists(EMBEDDING_PATH):
        print("loading cached embeddings")
        return torch.load(EMBEDDING_PATH)
    else:
        print("building index")
        all_embeddings = build_index(model,device)
        print("saving cached embeddings")
        torch.save(all_embeddings, EMBEDDING_PATH)
        return all_embeddings

