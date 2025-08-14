# test the model
# ChatGPTCode
# import torch
# from transformers import AutoModelForSequenceClassification, AutoTokenizer
# from torch.utils.data import DataLoader
# from sklearn.metrics import classification_report
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# model_path = "./saved_parsbert_model"
# model = AutoModelForSequenceClassification.from_pretrained(model_path)
# tokenizer = AutoTokenizer.from_pretrained(model_path)
# model.to(device)
# model.eval()
#
# val_loader = DataLoader(val_dataset, batch_size=8)
#
# all_preds = []
# all_labels = []
#
# with torch.no_grad():
#     for batch in val_loader:
#         input_ids = batch['input_ids'].to(device)
#         attention_mask = batch['attention_mask'].to(device)
#         labels = batch['labels'].to(device)
#
#         outputs = model(input_ids=input_ids, attention_mask=attention_mask)
#         logits = outputs.logits
#         preds = torch.argmax(logits, dim=1)
#
#         all_preds.extend(preds.cpu().numpy())
#         all_labels.extend(labels.cpu().numpy())
#
# print("\n📊 ParsBERT Evaluation Report:")
# print(classification_report(all_labels, all_preds, digits=3))
# GrokCode
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from hazm import Normalizer
import re
import pickle
import os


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

label_encoder_path = "label_encoder.pkl"
if os.path.exists(label_encoder_path):

    with open(label_encoder_path, "rb") as f:
        le = pickle.load(f)
    df['encoded_label'] = le.transform(df['label'])
else:

    print("Warning: Label encoder file not found. Creating a new one, which may cause label mismatch.")
    le = LabelEncoder()
    df['encoded_label'] = le.fit_transform(df['label'])

    with open(label_encoder_path, "wb") as f:
        pickle.dump(le, f)

label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Label Mapping:", label_mapping)

_, val_texts, _, val_labels = train_test_split(
    df['clean_text'].tolist(), df['encoded_label'].tolist(),
    test_size=0.2, random_state=42, stratify=df['encoded_label']
)

model_path = "./saved_parsbert_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

val_dataset = SentimentDataset(val_encodings, val_labels)

model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()

val_loader = DataLoader(val_dataset, batch_size=8)

all_preds = []
all_labels = []

with torch.no_grad():
    for batch in val_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

target_names = [str(cls) for cls in le.classes_]

print("\n📊 ParsBERT Evaluation Report:")
# print(classification_report(all_labels, all_preds, digits=3, target_names=le.classes_))
print(classification_report(all_labels, all_preds, digits=3, target_names=target_names))
