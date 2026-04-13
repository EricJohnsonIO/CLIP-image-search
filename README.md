Clip Image Search

Simple image retrieval system using OpenAI CLIP Model.  You can search a small dataset using either text or  another image, and it returns visually or textually similar images.

---

What it does

- Text -> Image Search ("A small monkey")
- Image -> Similar image search
- Computes CLIP embeddings of pytorch dataset for fast retrieval 
- Streamlit UI 

---
How it Works

Images and text are encoded using CLIP Vit32 into a shared embedding space

At a high Level

Input -> CLIP encoder -> Input Embedding -> Cosing similarity search -> Display k results

An index of image embeddings will be computed when first run, then cached as a pt file

If there is a cached index, at runtime only the query is encoded and compared to the cached index encodings

Score is determined by the cosine similarity,

Since index embeddings are pre normalized, cosine similarity reduces to the dot products


---
Datasets
This project uses STL-10 dataset (unlabeled split)
https://cs.stanford.edu/~acoates/stl10/

Adam Coates, Honglak Lee, Andrew Y. Ng An Analysis of Single Layer Networks in Unsupervised Feature Learning AISTATS, 2011.

This project uses a subset (~1k images) for faster iteration and prototyping

Tech Stack
-PyTorch
- OpenAi CLIP
- torchvision
- StreamLit
- PIL

---
Run Locally
Install Dependencies
``` bash
pip install torch torchvision streamlit ftfy regex tqdm git+https://github.com/openai/CLIP.git
```

``` bash
streamlit run ui.py

```
First Run
It will download the dataset if it doesn't find it in data
Then it will build the index of embeddings for that dataset