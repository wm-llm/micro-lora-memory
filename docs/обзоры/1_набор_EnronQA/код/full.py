"""Полные ящики EnronQA: вся почта из enron_corpus_0922, а не только письма с вопросами. Размеры, внешние и похожие письма, поиск BM25. Kaggle, без видеокарты."""
import json
import re
import time

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from transformers import AutoTokenizer

QA, CORPUS = "MichaelR207/enron_qa_0922", "MichaelR207/enron_corpus_0922"
K1, B = 1.5, 0.75
SIMILAR = 0.8  # косинус TF-IDF, с которого письма считаем почти одинаковыми
VAGUE = re.compile(r"\b(?:the|this) (?:e-?mail|message)\b", re.IGNORECASE)
ANCHOR = re.compile(r"(?<=[^\s.?!] )[\"'(]?[A-Z]|\d")
started = time.time()


def log(text):
    print(f"{time.time() - started:6.0f} с  {text}", flush=True)


def load(repo, split):
    """Все части одного раздела набора."""
    names = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(f"data/{split}-")]
    return pd.concat([pd.read_parquet(hf_hub_download(repo, n, repo_type="dataset")) for n in sorted(names)], ignore_index=True)


def lengths(texts, batch=5000):
    """Длина каждого текста в токенах."""
    return np.array([len(ids) for i in range(0, len(texts), batch) for ids in tokenizer(texts[i:i + batch], add_special_tokens=False)["input_ids"]])


def gold_ranks(docs, questions, gold, batch=256):
    """Место нужного письма в выдаче BM25; при равных баллах берётся худшее место."""
    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=True, dtype=np.float32)
    counts = vectorizer.fit_transform(docs).tocsr()
    size = np.asarray(counts.sum(1)).ravel()
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(1 + (len(docs) - df + .5) / (df + .5))
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    norm = K1 * (1 - B + B * size / size.mean())
    counts.data = (counts.data * (K1 + 1) / (counts.data + norm[rows]) * idf[counts.indices]).astype(np.float32)
    queries, ranks = vectorizer.transform(questions), []
    for start in range(0, len(questions), batch):
        scores = (queries[start:start + batch] @ counts.T).toarray()
        target = scores[np.arange(len(scores)), gold[start:start + batch]]
        ranks.append((scores >= target[:, None]).sum(1))
    return np.concatenate(ranks)


def similar_share(texts):
    """Доля писем, у которых в ящике есть почти такое же."""
    matrix = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    best = []
    for start in range(0, len(texts), 500):
        scores = (matrix[start:start + 500] @ matrix.T).toarray()
        scores[np.arange(len(scores)), np.arange(start, start + len(scores))] = 0
        best.append(scores.max(1))
    return float((np.concatenate(best) >= SIMILAR).mean())


corpus, test, train, dev = load(CORPUS, "train"), load(QA, "test"), load(QA, "train"), load(QA, "dev")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
log("загружено")
corpus["tokens"] = lengths(corpus.email.tolist())
asked = set(test.path)
corpus["asked"] = corpus.path.isin(asked)
per_letter = sum(frame.set_index("path").questions.map(len) for frame in (train, dev, test))
own = corpus.set_index("path").email
info = {
    "ревизии": {repo: HfApi().dataset_info(repo).sha for repo in (QA, CORPUS)},
    "писем во всей почте": len(corpus), "писем с вопросами": int(corpus.asked.sum()), "писем с вопросами нет в почте": len(asked - set(corpus.path)),
    "повторов path в почте": int(corpus.path.duplicated().sum()),
    "текст письма совпадает": round(float((test.email.values == own[~own.index.duplicated()].reindex(test.path).values).mean()) * 100, 2),
    "вопросов на письмо, меньше всего": int(per_letter.min()), "писем с числом вопросов": {str(k): int(v) for k, v in per_letter.value_counts().sort_index().items()},
    "токенов в письме, медиана": {"с вопросами": float(corpus.tokens[corpus.asked].median()), "без вопросов": float(corpus.tokens[~corpus.asked].median())},
    "писем из ConcurrentQA": {"с вопросами": int(corpus.concurrentqa[corpus.asked].notna().sum()), "без вопросов": int(corpus.concurrentqa[~corpus.asked].notna().sum())}}
log("состав проверен")

questions = pd.DataFrame({"path": test.path, "user": test.user, "q": test.questions.map(list)}).explode("q").dropna().reset_index(drop=True)
ranks = np.zeros(len(questions), dtype=int)
boxes = []
for user, index in corpus.groupby("user").groups.items():
    rows = corpus.loc[index].reset_index(drop=True)
    part = questions[questions.user == user]
    place = {path: number for number, path in enumerate(rows.path)}
    if len(part):
        ranks[part.index] = gold_ranks(rows.email.tolist(), part.q.tolist(), part.path.map(place).to_numpy())
    found = ranks[part.index]
    boxes.append({"ящик": user, "писем": len(rows), "с вопросами": int(rows.asked.sum()), "токенов": int(rows.tokens.sum()), "вопросов": len(part),
                  "первое место, %": round(float((found <= 1).mean()) * 100, 1), "первые 5, %": round(float((found <= 5).mean()) * 100, 1),
                  "снаружи, %": round(float((~rows.sender.fillna("").str.lower().str.contains("enron")).mean()) * 100),
                  "похожих, %": round(similar_share(rows.contents.fillna("").tolist()) * 100) if len(rows) > 1 else 0})
log("поиск посчитан")
table = pd.DataFrame(boxes)
sizes = table.set_index("ящик")["токенов"]
middle = questions.user.isin(sizes[(sizes >= 80000) & (sizes < 150000)].index)
info["ящиков"] = len(table)
info["писем в ящике"] = {"медиана": float(table["писем"].median()), "мин": int(table["писем"].min()), "макс": int(table["писем"].max())}
info["токенов в ящике"] = {"медиана": float(sizes.median()), "мин": int(sizes.min()), "макс": int(sizes.max()), "всего": int(sizes.sum())}
info["токенов в письме"] = {"медиана": float(corpus.tokens.median()), "мин": int(corpus.tokens.min()), "макс": int(corpus.tokens.max())}
info["ящиков влезает"] = {str(w): int((sizes <= w).sum()) for w in (32768, 131072)}
unclear = (questions.q.str.contains(VAGUE) & ~questions.q.str.contains(ANCHOR)).to_numpy()  # правило для неясных вопросов
info["BM25 в полном ящике"] = {name: {"вопросов": int(mask.sum()), **{f"первые {k}": round(float((ranks[mask] <= k).mean()) * 100, 1) for k in (1, 5, 10)}}
                               for name, mask in (("все", np.ones(len(questions), bool)), ("ящики 80-150 тыс.", middle.to_numpy()), ("неясные", unclear), ("остальные", ~unclear))}
table.sort_values("токенов").to_csv("полные_ящики.csv", index=False, encoding="utf-8")
with open("полные_итог.json", "w", encoding="utf-8") as file:
    json.dump(info, file, ensure_ascii=False, indent=1)
print(json.dumps(info, ensure_ascii=False, indent=1))
log("готово")
