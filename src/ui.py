
import streamlit as st
import torch
import torchvision.datasets
from PIL import Image

from build_index import load_or_build_index, similarity

from model import CLIPEmbedding

st.set_page_config(page_title="Image Similarity Search", layout="wide")



@st.cache_resource
def load_model_and_index():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPEmbedding(device)
    with st.spinner("Loading embeddings..."):
        embedding = load_or_build_index(model,device)
    return model, embedding, device


model, all_embeddings, device = load_model_and_index()


#UI
st.title("Image Similarity Search")
mode = st.radio("Search mode", ["Image", "Text"])

st.write("Upload an image or text to find similar images in ST10")
k = st.slider("Number of similar images", 1,20,5)



# load dataset
@st.cache_resource
def load_dataset():
    return torchvision.datasets.STL10(root="./data", split="unlabeled", download=True)
dataset = load_dataset()

#Display function
def show_results(scores, indexes):
    st.subheader("Similar Images")
    cols = st.columns(k)
    for i, idx in enumerate(indexes):
        img,_ = dataset[idx]
        with cols[i]:
            st.image(img,caption=f"Score: {scores[i].item():.3f}",width="stretch")



#Image Mode Input
if mode == "Image":
    uploaded_filed = st.file_uploader("Choose an image", type=["png","jpg","jpeg"])
    if uploaded_filed is not None:
        image = Image.open(uploaded_filed).convert("RGB")

        st.subheader("Query image")
        st.image(image, width=300)

        temp_path = "temp_query.jpg"
        image.save(temp_path)

        img_embeddings = model.encode_image_path(temp_path)

        scores, indexes = similarity(img_embeddings, all_embeddings, k)
        show_results(scores, indexes)
# Text mode
elif mode == "Text":
    query = st.text_input("Enter image description (<10 words)")

    if query: # empty string is not none,
        text_embeddings = model.encode_text(query)
        scores, indexes = similarity(text_embeddings, all_embeddings, k)
        show_results(scores, indexes)
