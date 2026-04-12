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

