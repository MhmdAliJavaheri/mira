import pandas as pd
from hazm import Normalizer
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

from imblearn.over_sampling import RandomOverSampler
from hazm import word_tokenize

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

# df['clean_text'] = df['text'].apply(lambda x: normalizer.normalize(x))


df['tokens'] = df['clean_text'].apply(word_tokenize)

lexicon = {
    'عالی': 2, 'خوب': 1, 'محشر': 2, 'دوست‌داشتنی': 2, 'بد': -1,
    'افتضاح': -2, 'ناامیدکننده': -2, 'ضعیف': -1, 'عصبانی': -2,
    'خسته‌کننده': -1, 'خوشحال': 2, 'ناراحت': -2, 'شاد': 2,
    'گریه': -2, 'لبخند': 2
}


def analyze_sentiment(tokens):
    score = sum(lexicon.get(word, 0) for word in tokens)
    if score >= 2:
        return 2
    elif score == 1:
        return 1
    elif score == 0:
        return 0
    elif score == -1:
        return -1
    else:
        return -2


df['lexicon_sentiment'] = df['tokens'].apply(analyze_sentiment)

from sklearn.metrics import classification_report

print("\nLexicon-Based Sentiment Analysis Report:\n")
print(classification_report(df['label'], df['lexicon_sentiment'], digits=3))
