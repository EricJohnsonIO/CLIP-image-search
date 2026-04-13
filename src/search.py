import torch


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
