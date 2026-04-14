from pathlib import Path
import os

class Settings:
    def __init__(self):
        self.BASE_DIR = Path(__file__).resolve().parent.parent

        self.ASSETS_DIR = self.BASE_DIR / "assets"
        self.EMBEDDINGS_DIR = self.BASE_DIR / "embeddings"
        self.DATASET_DIR = self.BASE_DIR / "datasets"

        self.SUBSET_EMBEDDINGS = self.ASSETS_DIR / "stl10_subset_embeddings.pt"
        self.DATASET_EMBEDDINGS = self.EMBEDDINGS_DIR / "stl10_embeddings.pt"

        self.SUBSET_IMAGES_DIR = self.ASSETS_DIR / "stl10_subset_images"

        # dataset from ImageFolder function needs a dir of class dirs, to work.
        self.SUBSET_IMAGES_DUMMY = self.SUBSET_IMAGES_DIR / "dummy_class"

        self.ASSETS_INDEXES = self.ASSETS_DIR / "indexes.json"




settings = Settings()



        #../assets/stl10_subset_images