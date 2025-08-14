import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from hazm import Normalizer
from tqdm import tqdm
import re

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

df = pd.read_csv("./Dataset/balanced.csv", header=None, names=["text", "label"])

normalizer = Normalizer()


def clean_text(text):
    text = normalizer.normalize(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


df['clean_text'] = df['text'].apply(clean_text)

le = LabelEncoder()
df['encoded_label'] = le.fit_transform(df['label'])
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Label Mapping:", label_mapping)

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['clean_text'].tolist(), df['encoded_label'].tolist(),
    test_size=0.2, random_state=42, stratify=df['encoded_label']
)

model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)


class SentimentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = SentimentDataset(train_encodings, train_labels)
val_dataset = SentimentDataset(val_encodings, val_labels)

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5)
model.to(device)

optimizer = AdamW(model.parameters(), lr=5e-5)  # Works with torch.optim.AdamW

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)

epochs = 2
model.train()

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}")
    loop = tqdm(train_loader, leave=True)
    for batch in loop:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        loop.set_description(f"Epoch {epoch + 1}")
        loop.set_postfix(loss=loss.item())

model.save_pretrained("./saved_parsbert_model")
tokenizer.save_pretrained("./saved_parsbert_model")

print("\nمدل با موفقیت ذخیره شد در مسیر: ./saved_parsbert_model")
