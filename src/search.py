import torch


def similarity(img_embedding: torch.Tensor, res_embeddings: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes top k similarity scores between query image embedding and a set of embeddings

    :param img_embedding: Shape (1,D)
    :param res_embeddings: Shape (N,D)
    :param k: number of top matches to return
    :return:tuple[scores, indexes]: both tensors shape (k,)
    """
    img_embedding = img_embedding.cpu()
    res_embeddings = res_embeddings.cpu()
    similarities = res_embeddings @ img_embedding.T #10000,1
    similarities = similarities.squeeze(1) #10000
    scores, indexes = torch.topk(similarities, k,sorted=True)
    return scores, indexes
