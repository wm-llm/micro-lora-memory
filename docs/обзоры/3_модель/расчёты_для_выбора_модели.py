"""Расчёты для выбора модели: окно на A100 40 ГБ, сколько ящиков EnronQA в него входит."""
import csv
from pathlib import Path

BOXES = Path(__file__).parents[1] / "1_набор_EnronQA/описание_ящиков.csv"
CARD_GB = 40 * 0.92 - 1  # запас 8% и 1 ГБ на служебное
ANSWER_TOKENS = 1000  # вопрос, шаблон и ответ

# название: веса в ГБ, слоёв с полным кэшем, голов кэша, размер головы, предел окна по карточке
MODELS = {
    "Qwen3-4B-Instruct-2507": (8.0, 36, 8, 128, 262_144),
    "Qwen3-VL-8B-Instruct, текстовая часть": (16.4, 36, 8, 128, 262_144),
    "Qwen3-4B-Instruct-2507, 4 бита": (2.7, 36, 8, 128, 262_144),
    "Qwen3-VL-8B-Instruct, текстовая часть, 4 бита": (6.1, 36, 8, 128, 262_144),
    "Qwen3-30B-A3B-Instruct-2507, 4 бита": (16.7, 48, 4, 128, 262_144),
    "Qwen3-8B, родное окно": (16.4, 36, 8, 128, 32_768),
    "Qwen3-8B, растянутое окно": (16.4, 36, 8, 128, 131_072),
    "Qwen3-8B, 4 бита, растянутое окно": (6.2, 36, 8, 128, 131_072),
    "Qwen3-14B, растянутое окно": (29.5, 40, 8, 128, 131_072),
    "Qwen3-14B, 4 бита, растянутое окно": (29.5 * 6.2 / 16.4, 40, 8, 128, 131_072),
}


def cache_bytes(layers, heads, head_size):
    """Сколько байт кэша занимает один токен: ключ и значение по 2 байта на каждом слое."""
    return 2 * layers * heads * head_size * 2


if __name__ == "__main__":
    with open(BOXES, encoding="utf-8-sig") as file:
        box_tokens = [float(row["токенов"]) for row in csv.DictReader(file, delimiter=";")]
    for name, (weights, layers, heads, head_size, limit) in MODELS.items():
        fits = (CARD_GB - weights) * 1e9 / cache_bytes(layers, heads, head_size)
        window = min(fits, limit)
        boxes = sum(tokens <= window - ANSWER_TOKENS for tokens in box_tokens)
        print(f"{name}: веса {weights:.1f} ГБ, по памяти {fits / 1000:.0f} тыс., окно {window / 1000:.0f} тыс., ящиков целиком {boxes} из {len(box_tokens)}")
