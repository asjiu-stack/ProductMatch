"""Reproduce ProductMatch text, CLIP image, and fusion validation scores."""
import argparse
import re
import unicodedata
from pathlib import Path

import faiss
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image, ImageFile
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


def clean_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text.lower().strip())


class ProductImages(Dataset):
    def __init__(self, frame, directory, transform):
        self.paths = [directory / str(name) for name in frame["image"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), index


def search(vectors, k):
    vectors = np.array(vectors, dtype="float32", order="C", copy=True)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    scores, neighbors = index.search(vectors, k)
    return vectors, scores, neighbors


def truth_sets(frame):
    groups = frame.groupby("label_group")["posting_id"].agg(lambda x: set(x.astype(str))).to_dict()
    return [groups[label] for label in frame["label_group"]]


def mean_f1(truth, predictions):
    return float(np.mean([2 * len(a & b) / (len(a) + len(b))
                          for a, b in zip(truth, predictions)]))


def predict(ids, scores, neighbors, threshold):
    return [{ids[i]} | {ids[int(j)] for score, j in zip(scores[i], neighbors[i])
                         if j >= 0 and score >= threshold}
            for i in range(len(ids))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(args.data_dir / "train.csv")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, val_idx = next(splitter.split(df, groups=df["label_group"]))
    val = df.iloc[val_idx].reset_index(drop=True)
    val["clean_title"] = val["title"].fillna("").map(clean_text)
    ids, truth = val["posting_id"].astype(str).tolist(), truth_sets(val)
    k = min(50, len(val))

    # Same text encoder and normalization as the original text notebook.
    text_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device=device)
    text_embeddings = text_model.encode(val["clean_title"].tolist(), batch_size=64,
        show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    tv, ts, tn = search(text_embeddings, k)

    clip, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    clip = clip.to(device).eval()
    loader = DataLoader(ProductImages(val, args.data_dir / "train_images", preprocess),
                        batch_size=64, shuffle=False, num_workers=0)
    vectors, order = [], []
    with torch.inference_mode():
        for images, idx in tqdm(loader):
            features = clip.encode_image(images.to(device)).float()
            vectors.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
            order.extend(idx.numpy().tolist())
    assert order == list(range(len(val)))
    iv, ims, imn = search(np.concatenate(vectors), k)

    records = []
    for model, scores, neighbors, thresholds in [
        ("text", ts, tn, np.arange(0.60, 1.00, 0.02)),
        ("image", ims, imn, np.arange(0.70, 1.00, 0.01))]:
        for threshold in thresholds:
            f1 = mean_f1(truth, predict(ids, scores, neighbors, threshold))
            records.append(dict(model=model, threshold=round(float(threshold), 2), f1=f1))
    candidates = []
    for i in range(len(val)):
        idx = np.union1d(tn[i], imn[i])
        idx = idx[idx >= 0]
        candidates.append((idx, tv[idx] @ tv[i], iv[idx] @ iv[i]))
    for alpha in [0.2, 0.4, 0.6, 0.8]:
        combined = [alpha * t + (1-alpha) * v for _, t, v in candidates]
        for threshold in np.arange(0.65, 1.00, 0.02):
            predictions = [{ids[i]} | {ids[int(j)] for j in idx[s >= threshold]}
                           for i, ((idx, _, _), s) in enumerate(zip(candidates, combined))]
            records.append(dict(model="fusion", text_weight=alpha,
                threshold=round(float(threshold), 2), f1=mean_f1(truth, predictions)))
    results = pd.DataFrame(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "threshold_results.csv", index=False)
    print(results.loc[results.groupby("model")["f1"].idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()
