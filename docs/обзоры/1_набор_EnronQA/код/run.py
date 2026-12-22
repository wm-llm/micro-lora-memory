"""Описание набора EnronQA: размеры ящиков, вопросы, ответы и поиск BM25 внутри ящика и по всему архиву. Kaggle, без видеокарты."""
import json
import re
import time

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoTokenizer

REPO = "MichaelR207/enron_qa_0922"
TOKENIZER = "Qwen/Qwen3-8B"
K1, B = 1.5, 0.75
TOPS = (1, 5, 10)
# Вопросы, которые называют письмо, но не говорят, какое именно.
VAGUE = re.compile(r"\b(?:the|this) (?:e-?mail|message)\b", re.IGNORECASE)
# Опора вопроса: имя, название, дата или число. Слово с заглавной буквы не первым в предложении либо цифра.
ANCHOR = re.compile(r"(?<=[^\s.?!] )[\"'(]?[A-Z]|\d")
started = time.time()
result = {"набор": REPO, "ревизия": HfApi().dataset_info(REPO).sha, "токенизатор": TOKENIZER, "BM25": {"k1": K1, "b": B}}


def log(text):
    print(f"{time.time() - started:6.0f} с  {text}", flush=True)


def quantiles(values):
    """Сводка распределения."""
    values = np.asarray(values, dtype=float)
    points = {"мин": 0, "10%": .1, "медиана": .5, "90%": .9, "макс": 1}
    return {"среднее": round(values.mean(), 1), **{name: round(float(np.quantile(values, q)), 1) for name, q in points.items()}}


def load(split):
    """Все части одного раздела набора."""
    names = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith(f"data/{split}-")]
    return pd.concat([pd.read_parquet(hf_hub_download(REPO, n, repo_type="dataset")) for n in sorted(names)], ignore_index=True)


def bm25_weights(docs):
    """Матрица «письмо × слово» с весами BM25 и словарь."""
    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=True, dtype=np.float32)
    counts = vectorizer.fit_transform(docs).tocsr()
    lengths = np.asarray(counts.sum(1)).ravel()
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(1 + (len(docs) - df + .5) / (df + .5))
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    norm = K1 * (1 - B + B * lengths / lengths.mean())
    counts.data = (counts.data * (K1 + 1) / (counts.data + norm[rows]) * idf[counts.indices]).astype(np.float32)
    return counts, vectorizer


def gold_ranks(docs, questions, gold, batch=256):
    """Место нужного письма в выдаче BM25; при равных баллах берётся худшее место."""
    weights, vectorizer = bm25_weights(docs)
    queries = vectorizer.transform(questions)
    ranks = []
    for start in range(0, len(questions), batch):
        scores = (queries[start:start + batch] @ weights.T).toarray()
        target = scores[np.arange(len(scores)), gold[start:start + batch]]
        ranks.append((scores >= target[:, None]).sum(1))
    return np.concatenate(ranks)


def recall(ranks):
    return {f"среди первых {k}": round(float((ranks <= k).mean()) * 100, 1) for k in TOPS}


splits = {name: load(name) for name in ("train", "dev", "test")}
log("загружено")
test = splits["test"]
result["писем"] = {k: len(v) for k, v in splits.items()}
result["вопросов"] = {k: int(v.questions.map(len).sum()) for k, v in splits.items()}
result["письма одни и те же во всех разделах"] = bool(all(set(v.path) == set(test.path) for v in splits.values()))
result["повторов path"] = int(test.path.duplicated().sum())
result["повторов текста письма"] = int(test.email.duplicated().sum())

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
emails = test.email.tolist()
tokens = np.array([len(ids) for i in range(0, len(emails), 2000) for ids in tokenizer(emails[i:i + 2000], add_special_tokens=False)["input_ids"]])
test["tokens"] = tokens
log("токены посчитаны")

boxes = test.groupby("user").agg(писем=("path", "size"), токенов=("tokens", "sum"))
for name, frame in splits.items():
    boxes[f"вопросов_{name}"] = frame.assign(n=frame.questions.map(len)).groupby("user").n.sum()
result["ящиков"] = len(boxes)
result["токенов всего"] = int(tokens.sum())
result["по ящикам"] = {column: quantiles(boxes[column]) for column in boxes}
result["токенов в письме"] = quantiles(tokens)
limits = [0, 32768, 80000, 150000, 500000, 10**9]
result["ящиков по размеру в токенах"] = {f"{a}-{b}": int(((boxes.токенов >= a) & (boxes.токенов < b)).sum()) for a, b in zip(limits, limits[1:])}
middle = boxes[(boxes.токенов >= 80000) & (boxes.токенов < 150000)]
result["ящики 80-150 тыс."] = {column: quantiles(middle[column]) for column in middle}

long = pd.DataFrame({"path": test.path, "user": test.user, "email": test.email, "row": np.arange(len(test)),
                     "question": test.questions.map(list), "answer": test.gold_answers.map(list)})
long = long.explode(["question", "answer"]).dropna(subset=["question"]).reset_index(drop=True)
result["слов в вопросе"] = quantiles(long.question.str.split().map(len))
result["слов в ответе"] = quantiles(long.answer.str.split().map(len))
long["vague"] = long.question.str.contains(VAGUE)
result["вопросов с «the email» или «the message», %"] = round(long.vague.mean() * 100, 1)
long["bare"] = ~long.question.str.contains(ANCHOR)
result["вопросов без имени, даты и числа, %"] = {"все": round(long.bare.mean() * 100, 1), "письмо не названо": round(long.bare[long.vague].mean() * 100, 1)}
result["повторов вопроса внутри ящика"] = int(long.duplicated(["user", "question"]).sum())

ranks = np.zeros(len(long), dtype=int)
rows_by_user = {user: index.to_numpy() for user, index in test.groupby("user").groups.items()}
for user, index in long.groupby("user").groups.items():
    docs = rows_by_user[user]
    part = long.loc[index]
    ranks[index.to_numpy()] = gold_ranks([emails[i] for i in docs], part.question.tolist(), np.searchsorted(docs, part.row.to_numpy()))
long["rank"] = ranks
log("BM25 внутри ящиков посчитан")
in_middle = long.user.isin(middle.index)
by_box = long[in_middle].groupby("user")["rank"].apply(lambda r: (r <= 5).mean() * 100)
result["BM25 внутри ящика"] = {
    "вопросов": len(long), "все": recall(long["rank"]),
    "письмо не названо": recall(long["rank"][long.vague]), "остальные": recall(long["rank"][~long.vague]),
    "без имени, даты и числа": recall(long["rank"][long.bare]), "с именем, датой или числом": recall(long["rank"][~long.bare]),
    "письмо не названо и нет имени, даты, числа": {"вопросов": int((long.bare & long.vague).sum()), **recall(long["rank"][long.bare & long.vague])},
    "ящики 80-150 тыс.": {"вопросов": int(in_middle.sum()), **recall(long["rank"][in_middle])},
    "ящики 80-150 тыс., среди первых 5, разброс по ящикам": quantiles(by_box)}
sample = long.sample(5000, random_state=0)
result["5000 случайных вопросов"] = {
    "BM25 по всему архиву": recall(gold_ranks(emails, sample.question.tolist(), sample.row.to_numpy(), batch=64)),
    "BM25 внутри ящика": recall(sample["rank"])}
log("BM25 по архиву посчитан")

boxes["BM25 среди первых 5, %"] = long.groupby("user")["rank"].apply(lambda r: round((r <= 5).mean() * 100, 1))
boxes.sort_values("токенов").to_csv("ящики.csv", encoding="utf-8")
result["секунд"] = round(time.time() - started)
with open("итог.json", "w", encoding="utf-8") as file:
    json.dump(result, file, ensure_ascii=False, indent=1)
print(json.dumps(result, ensure_ascii=False, indent=1))

short = in_middle & (long.email.str.len() < 1500)
cases = {"случайный": long[short].sample(14, random_state=1), "BM25 не нашёл в первых 10": long[short & (long["rank"] > 10)].sample(8, random_state=1),
         "без имени, даты и числа": long[short & long.bare].sample(20, random_state=2), "худший ящик": long[long.user == by_box.idxmin()].sample(8, random_state=3)}
examples = [{"случай": name, "ящик": r["user"], "письмо": r["path"], "вопрос": r["question"], "ответ": r["answer"],
             "место в выдаче BM25": int(r["rank"]), "текст": r["email"]} for name, frame in cases.items() for _, r in frame.iterrows()]
with open("примеры.json", "w", encoding="utf-8") as file:
    json.dump(examples, file, ensure_ascii=False, indent=1)
