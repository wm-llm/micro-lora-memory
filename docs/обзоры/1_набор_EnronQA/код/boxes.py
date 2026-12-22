"""Содержание каждого ящика EnronQA: кто пишет, о чём, сколько рассылок и похожих писем; длина вопросов и ответов в токенах. Kaggle, без видеокарты."""
import ast
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from transformers import AutoTokenizer

REPO = "MichaelR207/enron_qa_0922"
REVISION = "c0b3a9190fd970e83cfbe7d399a08860e43e221e"
SIMILAR = 0.8  # косинус TF-IDF, с которого письма считаем почти одинаковыми
VAGUE = re.compile(r"\b(?:the|this) (?:e-?mail|message)\b", re.IGNORECASE)
ANCHOR = re.compile(r"(?<=[^\s.?!] )[\"'(]?[A-Z]|\d")
HEADER = r"(?s)Subject: (?P<subject>.*?)\nSender: (?P<sender>.*?)\nRecipients: (?P<recipients>.*?)\nFile: .*?\n=+\n(?P<body>.*)"
started = time.time()


def log(text):
    print(f"{time.time() - started:6.0f} с  {text}", flush=True)


def lengths(texts, batch=5000):
    """Длина каждого текста в токенах."""
    return np.array([len(ids) for i in range(0, len(texts), batch) for ids in tokenizer(texts[i:i + batch], add_special_tokens=False)["input_ids"]])


def quantiles(values):
    """Сводка распределения."""
    points = {"мин": 0, "10%": .1, "медиана": .5, "90%": .9, "макс": 1}
    return {"среднее": round(float(np.mean(values)), 1), **{name: round(float(np.quantile(values, q)), 1) for name, q in points.items()}}


def similar_share(texts):
    """Доля писем, у которых в ящике есть почти такое же."""
    matrix = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    best = []
    for start in range(0, len(texts), 500):
        scores = (matrix[start:start + 500] @ matrix.T).toarray()
        scores[np.arange(len(scores)), np.arange(start, start + len(scores))] = 0
        best.append(scores.max(1))
    return float((np.concatenate(best) >= SIMILAR).mean())


names = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION) if f.startswith("data/test-")]
test = pd.concat([pd.read_parquet(hf_hub_download(REPO, n, repo_type="dataset", revision=REVISION)) for n in sorted(names)], ignore_index=True)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
log("загружено")

parts = test.email.str.extract(HEADER)
log(f"заголовок не разобран у {int(parts.body.isna().sum())} писем")
test = pd.concat([test, parts], axis=1)
test["body"] = test.body.fillna(test.email)
test["folder"] = test.path.str.split("/").str[1]
test["tokens"] = lengths(test.email.tolist())
questions = pd.DataFrame({"user": test.user, "q": test.questions.map(list), "a": test.gold_answers.map(list)}).explode(["q", "a"]).dropna().reset_index(drop=True)
questions["qt"], questions["at"] = lengths(questions.q.tolist()), lengths(questions.a.tolist())
questions["vague"] = questions.q.str.contains(VAGUE) & ~questions.q.str.contains(ANCHOR)
summary = {"ревизия": REVISION, "вопросов": len(questions), "токенов в вопросе": quantiles(questions["qt"]), "токенов в ответе": quantiles(questions["at"])}
print(json.dumps(summary, ensure_ascii=False))
with open("токены_вопросов.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, ensure_ascii=False, indent=1)
log("токены посчитаны")

words = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=20, max_df=0.3, binary=True, dtype=np.float32)
present = words.fit_transform(test.subject.fillna("") + "\n" + test.body).tocsr()
vocabulary = np.array(words.get_feature_names_out())
overall = np.asarray(present.mean(0)).ravel()
log("слова посчитаны")

profiles = []
for user, index in test.groupby("user").groups.items():
    rows, box = test.loc[index], index.to_numpy()
    share = np.asarray(present[box].mean(0)).ravel()
    distinct = np.argsort(-(share * np.log((share + 1e-4) / (overall + 1e-4))))[:25]
    senders = rows.sender.fillna("").str.lower()
    subjects = rows.subject.dropna()
    asked = questions[questions.user == user]
    profiles.append({
        "ящик": user, "писем": len(rows), "токенов": int(rows.tokens.sum()), "токенов в письме, медиана": int(rows.tokens.median()),
        "вопросов": len(asked), "неясных вопросов, %": round(float(asked.vague.mean()) * 100, 1),
        "писем с адресов вне Enron, %": round(float((~senders.str.contains("enron")).mean()) * 100),
        "почти одинаковых писем, %": round(similar_share(rows.body.tolist()) * 100),
        "папки": dict(Counter(rows.folder).most_common(6)), "отправители": dict(Counter(senders).most_common(6)),
        "слова": vocabulary[distinct].tolist(), "темы": subjects.sample(min(14, len(subjects)), random_state=0).str[:80].tolist()})
log("ящики описаны")
with open("профили_ящиков.json", "w", encoding="utf-8") as file:
    json.dump(profiles, file, ensure_ascii=False, indent=1)
