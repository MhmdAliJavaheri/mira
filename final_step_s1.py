import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from hazm import Normalizer
import re
from sklearn.preprocessing import LabelEncoder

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
    df['clean_text'].tolist(), df['encoded_label'].tolist(), test_size=0.2, random_state=42,
    stratify=df['encoded_label']
)

model_name = "HooshvareLab/bert-fa-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)
