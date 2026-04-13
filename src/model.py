import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights
from PIL import Image

class ResNetEmbedding(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

        print("Using device: {}".format(self.device))
        weights = ResNet50_Weights.DEFAULT
        self.preprocess = weights.transforms()

        self.model = models.resnet50(weights=weights)
        self.model.fc = nn.Identity()
        self.model = self.model.to(self.device)
        self.model.eval()
        print("Model device loaded: ", next(self.model.parameters()).device)


    def forward(self, x):
        emb = self.model(x)
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    def encode_image(self, img_path):
        img = Image.open(img_path).convert('RGB')
        img = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            emb_image = self.forward(img)
        return emb_image


import clip

class CLIPEmbedding():
    def __init__(self, device):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.model.eval()
        self.dim = self.model.encode_text(clip.tokenize(["Dim Embedding Check"])).shape[-1]
        print("dim for clip embeding: ",self.dim)

    def encode_image_tensor(self, image_tensor):
        image_tensor = image_tensor.to(self.device)
        with torch.inference_mode():
            embedding = self.model.encode_image(image_tensor)
        return F.normalize(embedding, p=2, dim=1)

    def encode_pil_image(self, image):
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        return self.encode_image_tensor(image_tensor)

    def encode_text(self, text):
        tokenized_text = clip.tokenize([text]).to(self.device) # tokenize takes list of strings
        with torch.inference_mode():
            emb_text = self.model.encode_text(tokenized_text)
        emb_text = F.normalize(emb_text, p=2, dim=1)
        return emb_text






