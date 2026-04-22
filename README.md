# CLIP Image Search

Simple image retrieval system using OpenAI CLIP.
You can search a dataset using either text or another image, and it returns similar images.

---

## What it does

- Text -> Image Search (e.g  "A small monkey")
- Image -> Similar image search
- Computes CLIP embeddings for fast retrieval 
- Streamlit UI for interaction

---
## How it Works

Images and text are encoded using CLIP Vit32 into a shared embedding space

At a high Level

Input -> CLIP encoder ->  Embedding -> similarity search -> Display k results

- An index of image embeddings will be computed on first run and saved to disk
- On later runs, only the query is encoded
- Similarity is determined by the cosine similarity,
- Since  embeddings are normalized, cosine similarity reduces to the dot product
- There is an option to use a smaller pre built subset to avoid the 2gb dataset download


---
## Dataset
This project uses STL-10 dataset (unlabeled split)

A subset ~1k images is included for faster iterations and demo purposes

https://cs.stanford.edu/~acoates/stl10/

Adam Coates, Honglak Lee, Andrew Y. Ng An Analysis of Single Layer Networks in Unsupervised Feature Learning AISTATS, 2011.

This project uses a subset (~1k images) for faster iteration and prototyping

## Tech Stack
-PyTorch
- OpenAi CLIP
- torchvision
- StreamLit
- PIL

---

#### Mac/Linux
```bash
python -m venv venv
source venv/bin/activate
pip install torch Pillow torchvision streamlit tqdm git+https://github.com/openai/CLIP.git
streamlit run ui.py
```
#### Windows Powershell 
```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m venv venv
venv\Scripts\Activate.ps1
pip install torch Pillow torchvision streamlit tqdm git+https://github.com/openai/CLIP.git
streamlit run ui.py

```

