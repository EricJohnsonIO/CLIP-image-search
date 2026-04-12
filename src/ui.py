from operator import index

import streamlit as st
import torch
from PIL import Image
import matplotlib.pyplot as plt
from networkx.algorithms.bipartite.cluster import modes
from torch.nn.functional import embedding
from torch.xpu import device

from build_index import load_or_build_index, similarity

from model import ResNetEmbedding

st.set_page_config(page_title="Image Similarity Search", layout="wide")

@st.cache_resource
def load_model_and_index():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNetEmbedding(device)
    embedding = load_or_build_index(model,device)
    return model, embedding, device

model, all_embeddings, device = load_model_and_index()

st.title("Image Similarity Search")
st.write("Upload an image to find similar images in ST10")

uploaded_filed = st.file_uploader("Choose an image", type=["png","jpg","jpeg"])
k = st.slider("Number of similar images", 1,20,5)

if uploaded_filed is not None:
    image = Image.open(uploaded_filed).convert("RGB")

    st.subheader("Query image")
    st.image(image, width=300)

    temp_path = "temp_query.jpg"
    image.save(temp_path)

    img_embeddings = model.encode_image(temp_path)

    scores, indixes = similarity(img_embeddings, all_embeddings,k)
    st.subheader("Similar Images")
    cols = st.columns(k)

    import torchvision.datasets
    dataset = torchvision.datasets.STL10(root="./data", split="unlabeled", download=True)
    for i, idx in enumerate(indixes):
        img,_ = dataset[idx]
        with cols[i]:
            st.image(img,caption=f"Score: {scores[i].item():.3f}",width="stretch")
