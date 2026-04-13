import torch


def similarity(img_embedding, res_embeddings, k):
    img_embedding = img_embedding.cpu()
    res_embeddings = res_embeddings.cpu()
    similarities = res_embeddings @ img_embedding.T #10000,1
    similarities = similarities.squeeze(1) #10000
    scores, indexes = torch.topk(similarities, k,sorted=True)
    return scores, indexes
