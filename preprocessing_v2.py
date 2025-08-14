import pandas as pd
from hazm import Normalizer
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

from imblearn.over_sampling import RandomOverSampler

df = pd.read_csv("./Dataset/balanced.csv", header=None, names=["text", "label"])

normalizer = Normalizer()


def clean_text(text):
    text = normalizer.normalize(text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


df['clean_text'] = df['text'].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label'])

persian_stopwords = set([
    'و', 'در', 'به', 'از', 'که', 'می', 'را', 'با', 'برای', 'این',
    'آن', 'تا', 'ای', 'است', 'بود', 'شد', 'نیز', 'هم', 'اما', 'اگر',
    'یا', 'چه', 'یک', 'هر', 'همه', 'همین', 'چند', 'درباره', 'روی', 'کند',
    'کرد', 'شدن', 'خواهد', 'نمی', 'باید', 'تواند', 'دیگر', 'زیرا', 'چرا',
    'او', 'من', 'ما', 'تو', 'آنها', 'ایشان', 'وی', 'باشد', 'نیست',
    'بی', 'توسط', 'مثل', 'هنوز', 'بدون', 'حتی', 'کنند', 'میتواند'
])

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=10000,
    stop_words=list(persian_stopwords)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

ros = RandomOverSampler(random_state=42)
X_train_balanced, y_train_balanced = ros.fit_resample(X_train_vec, y_train)

model = MultinomialNB()
model.fit(X_train_balanced, y_train_balanced)

y_pred = model.predict(X_test_vec)
print(classification_report(y_test, y_pred, digits=3))
