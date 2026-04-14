
import streamlit as st
import torch
import torchvision.datasets

import time
from PIL import Image
from torch.utils.data import TensorDataset

from src.index import load_or_build_index
from src.search import similarity

from src.model import CLIPEmbedding
from config.settings import settings

SUBSET_MODE_SUBSET = "Use small subset of dataset and precomputed embeddings"
SUBSET_MODE_FULL = "Download Full Dataset: 2gb then compute embedding"





st.set_page_config(page_title="Image Similarity Search", layout="wide")


use_subset = st.radio("Dataset mode:",
                           [SUBSET_MODE_SUBSET, SUBSET_MODE_FULL]) == SUBSET_MODE_SUBSET

def load_model_and_index():
    """
    Load model and embeddings once, this will get rerun on interaction
    :return:
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPEmbedding(device)
    with st.spinner("Building embeddings index or downloading dataset..."):
        embedding = load_or_build_index(model,device, use_subset)
    return model, embedding, device


model, all_embeddings, device = load_model_and_index()


#UI
st.title("Image Similarity Search")
mode = st.radio("Search mode", ["Image", "Text"])

st.write("Upload an image or text to find similar images in ST10")
k = st.slider("Number of similar images", 1,20,5)



def load_raw_dataset():
    """
    Loading raw dataset for display purposes
    :return:
    """
    if use_subset:
        print("Using Subset")
        return torchvision.datasets.ImageFolder(root=settings.SUBSET_IMAGES_DIR, transform=None)
    print("Using full")
    return torchvision.datasets.STL10(root=settings.DATASET_DIR, split="unlabeled", download=True, transform=None)
raw_dataset = load_raw_dataset()

#Display function
def show_results(scores, indexes):
    st.subheader("Similar Images")
    cols = st.columns(k)
    for i, idx in enumerate(indexes):
        img,_ = raw_dataset[idx]
        with cols[i]:
            st.image(img,caption=f"Score: {scores[i].item():.3f}",width="stretch")



#Image Mode Input
if mode == "Image":
    uploaded_filed = st.file_uploader("Choose an image", type=["png","jpg","jpeg"])
    if uploaded_filed is not None:
        pil_image = Image.open(uploaded_filed).convert("RGB")

        st.subheader("Query image")
        st.image(pil_image, width=300)


        img_embeddings = model.encode_pil_image(pil_image)

        scores, indexes = similarity(img_embeddings, all_embeddings, k)
        show_results(scores, indexes)
# Text mode
elif mode == "Text":
    query = st.text_input("Enter image description (<10 words)")

    if query: # empty string is not none,
        text_embeddings = model.encode_text(query)
        scores, indexes = similarity(text_embeddings, all_embeddings, k)
        show_results(scores, indexes)
