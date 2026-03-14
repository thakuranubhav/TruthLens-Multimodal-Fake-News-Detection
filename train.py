import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os

from PIL import Image
from tqdm import tqdm

from transformers import CLIPProcessor, CLIPModel
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# ==============================
# Load Dataset
# ==============================

dataset_path = "dataset"

fake_df = pd.read_csv(os.path.join(dataset_path, "Fake.csv"))
true_df = pd.read_csv(os.path.join(dataset_path, "True.csv"))

fake_df["label"] = 1
true_df["label"] = 0

dataset = pd.concat([fake_df, true_df])

dataset["text"] = dataset["title"]

dataset = dataset[["text", "label"]]

dataset = dataset.sample(frac=1).reset_index(drop=True)

train_df, val_df = train_test_split(dataset, test_size=0.2, random_state=42)

print("Train samples:", len(train_df))
print("Validation samples:", len(val_df))


# ==============================
# Load CLIP Model
# ==============================

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(device)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)


# ==============================
# Dummy Image (dataset has no images)
# ==============================

dummy_image = Image.new("RGB", (224, 224), "white")


# ==============================
# Feature Extraction
# ==============================

def extract_clip_features(text):

    inputs = clip_processor(
        text=[text],
        images=dummy_image,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    ).to(device)

    with torch.no_grad():
        outputs = clip_model(**inputs)

    image_features = outputs.image_embeds
    text_features = outputs.text_embeds

    features = torch.cat((image_features, text_features), dim=1)

    return features.cpu().numpy()[0]


# ==============================
# Precompute Features
# ==============================

print("Extracting CLIP features...")

train_features = []
train_labels = []

for text, label in tqdm(zip(train_df["text"], train_df["label"]), total=len(train_df)):

    feat = extract_clip_features(text)

    train_features.append(feat)
    train_labels.append(label)


train_features = np.array(train_features)
train_labels = np.array(train_labels)


# ==============================
# Dataset Class
# ==============================

class FeatureDataset(Dataset):

    def __init__(self, features, labels):

        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):

        return len(self.X)

    def __getitem__(self, idx):

        return self.X[idx], self.y[idx]


train_dataset = FeatureDataset(train_features, train_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)


# ==============================
# Classifier Model
# ==============================

class FakeNewsClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

    def forward(self, x):

        return self.model(x)


classifier = FakeNewsClassifier().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    classifier.parameters(),
    lr=1e-4
)


# ==============================
# Training
# ==============================

print("Training model...")

for epoch in range(5):

    classifier.train()

    total_loss = 0

    for X, y in train_loader:

        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        outputs = classifier(X)

        loss = criterion(outputs, y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")


# ==============================
# Save Model
# ==============================

torch.save(classifier.state_dict(), "classifier.pt")

print("Model saved as classifier.pt")