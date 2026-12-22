"""Сколько времени занимают подготовка и ответы у способов и у всего текста на A100 40 ГБ и на T4. Для A100 это расчёт, для двух T4 и модели 4B есть замер."""
import math

# пиковая скорость умножений (операций в секунду) и чтения памяти (байт в секунду) по паспорту, память в ГБ
CARDS = {
    "H20": (148e12, 4000e9, 96),
    "A100": (312e12, 1555e9, 40),
    "T4": (65e12, 320e9, 16),
}
TRAIN_SPEED = {"A100": 110e12, "T4": 11e12}  # сколько из пика выходит на обучении; допущение
FOUR_BIT_TRAIN_SLOWDOWN = 1.4  # допущение: замер, на котором оно стояло, с сайта убрали
T4_READ_SHARE = {"быстрое внимание": 0.45, "медленное": 0.25}  # доля пика умножений: замер vLLM на RTX 2080 Ti и наш замер на T4
# замер 22.12.2026: Kaggle, две T4 вместе, vLLM 0.21.0, Qwen3-4B-Instruct-2507 fp16, секунды; ответ 60 токенов
T4_MEASURED = {"прочитать 100 тыс.": 92.0, "ответ поверх кэша 100 тыс.": 4.68, "прочитать пять писем и ответить": 1.9, "диалоги, токенов в секунду": 944}
TWO_CARDS_GAIN = 1.5  # одна модель на двух T4; допущение
# сжать кэш одной статьи в 50 раз, секунды: Compaction (2602.16284), рисунок 1, одна H100, Qwen3-4B; сняты с векторного графика по точкам картриджа, часы которых записаны в коде авторов
COMPACTION = {"HighestAttnKeys-fast": 7.9, "HighestAttnKeys": 47, "OMP-fast": 85, "OMP": 308}
COMPACTION_TOKENS = 6340  # средняя длина статьи QuALITY; длинный текст сжимают по частям; берём части такой же длины, тогда время растёт как их число
# во сколько раз карта медленнее H100: от разницы в скорости памяти до разницы в умножениях fp32 (по паспорту: 3350 ГБ/с и 67e12 у H100)
SLOWER_THAN_H100 = {"A100": (3350 / 1555, 67 / 19.5), "T4": (3350 / 320, 67 / 8.1)}

# веса в ГБ, параметров в умножениях на токен, слоёв, ширина внимания, байт кэша на токен
MODELS = {
    "4B": (8.0, 4.02e9, 36, 4096, 147_456),
    "4B, 4 бита": (2.7, 4.02e9, 36, 4096, 147_456),
    "8B": (16.4, 7.57e9, 36, 4096, 147_456),
    "8B, 4 бита": (6.1, 7.57e9, 36, 4096, 147_456),
    "30B-A3B, 4 бита": (16.7, 3.35e9, 48, 4096, 98_304),
}

EXPERTS = {"30B-A3B, 4 бита": 3.35 / 30.5}  # какую долю весов читает один запрос; у остальных моделей все веса

# замеры Qwen на H20, SGLang, один запрос, ответ 2048 токенов: (вход, токенов в секунду вместе со входом)
MEASURED = {
    "4B": [(1, 133.13), (6144, 466.19), (14336, 789.25), (30720, 1165.75), (63488, 1423.98), (129042, 1371.04)],
    "4B, 4 бита": [(1, 199.71), (6144, 640.07), (14336, 1006.23), (30720, 1358.84), (63488, 1513.97), (129042, 1375.71)],
    "8B": [(1, 81.73), (6144, 296.25), (14336, 524.70), (30720, 832.67), (63488, 1112.78), (129042, 1173.32)],
    "8B, 4 бита": [(1, 144.11), (6144, 477.89), (14336, 770.44), (30720, 1075.91), (63488, 1254.91), (129042, 1198.06)],
}

BOX = 100_000  # токенов в ящике
LETTERS = 5 * 508  # пять писем средней длины
QUESTION, ANSWER = 100, 60  # вопрос с шаблоном и ответ
CARTRIDGE = 2048
QUESTIONS = 300  # медиана по ящикам 281 тестовый вопрос
BUDGETS = {"проба": (13.5e6, 55e6), "полностью": (108e6, 218e6)}  # сгенерировать токенов, прочитать при обучении


def read_seconds(model, card, tokens, before, share, gain=1.0):
    """Прочитать tokens новых токенов, если before уже лежат в кэше."""
    _, params, layers, width, _ = MODELS[model]
    pairs = tokens * before + tokens**2 / 2
    return (2 * params * tokens + 4 * layers * width * pairs) / (CARDS[card][0] * share * gain)


def weights_read(model, together):
    """Сколько ГБ весов читается за шаг, если вместе отвечают together запросов: чем их больше, тем больше разных экспертов."""
    weights = MODELS[model][0]
    return weights * (1 - (1 - EXPERTS[model]) ** together) if model in EXPERTS else weights


def write_seconds(model, card, tokens, context, memory_share, overhead, gain=1.0):
    """Написать tokens токенов ответа: на каждый читаются все веса и весь кэш."""
    weights, cache = weights_read(model, 1), MODELS[model][4]
    return tokens * (overhead + (weights * 1e9 + cache * context) / (CARDS[card][1] * memory_share * gain))


def fit():
    """Подобрать долю пика умножений, долю пика памяти и накладные расходы под замеры Qwen."""
    best = None
    for share in [x / 100 for x in range(15, 96, 5)]:
        for memory_share in [x / 100 for x in range(15, 96, 5)]:
            for overhead in [x / 1000 for x in range(1, 9)]:
                error = 0
                for model, rows in MEASURED.items():
                    for tokens, speed in rows:
                        real = (tokens + 2048) / speed
                        ours = read_seconds(model, "H20", tokens, 0, share) + write_seconds(model, "H20", 2048, tokens + 1024, memory_share, overhead)
                        error += math.log(ours / real) ** 2
                if best is None or error < best[0]:
                    best = (error, share, memory_share, overhead)
    count = sum(map(len, MEASURED.values()))
    return math.sqrt(best[0] / count), *best[1:]


def generate_speed(model, card, share, memory_share, overhead):
    """Токенов в секунду при синтезе диалогов: много диалогов сразу, общий кусок ящика 2000 токенов."""
    weights, params, _, _, cache = MODELS[model]
    free = CARDS[card][2] * 0.92 - 1 - weights
    dialogs = min(160, int(free * 1e9 / (cache * 900)))
    step = 3 * overhead + (weights * 1e9 + cache * 2450 * dialogs) / (CARDS[card][1] * memory_share) + 2 * params * dialogs / (CARDS[card][0] * share)
    return dialogs / step


def train_speed(model, card, prefix):
    """Токенов обучения в секунду; prefix: длина картриджа, у LoRA ноль."""
    _, params, layers, width, _ = MODELS[model]
    slow = FOUR_BIT_TRAIN_SLOWDOWN if "4 бита" in model else 1
    return TRAIN_SPEED[card] / (4 * params + 3 * 4 * layers * width * (prefix + 400)) / slow


def compaction_seconds(card, name):
    """Сжать кэш ящика в 50 раз: от и до, по двум оценкам скорости карты."""
    return sorted(COMPACTION[name] * BOX / COMPACTION_TOKENS * slower for slower in SLOWER_THAN_H100[card])


def show(seconds):
    return f"{seconds:.1f} с" if seconds < 100 else f"{seconds / 60:.0f} мин" if seconds < 7200 else f"{seconds / 3600:.1f} ч"


if __name__ == "__main__":
    error, fitted_share, memory_share, overhead = fit()
    print(f"подгонка под замеры Qwen: умножения {fitted_share:.0%} пика, память {memory_share:.0%}, накладные {overhead * 1000:.0f} мс на токен, средняя ошибка {math.expm1(error):.0%}")
    share = fitted_share
    ask = lambda model, card, new, cached, gain=1.0: (
        read_seconds(model, card, new, cached, share, gain) + write_seconds(model, card, ANSWER, cached + new, memory_share, overhead, gain))
    for model, card, count in [("4B", "A100", 1), ("8B", "A100", 1), ("8B, 4 бита", "A100", 1), ("30B-A3B, 4 бита", "A100", 1),
                               ("4B", "T4", 2), ("8B, 4 бита", "T4", 2), ("30B-A3B, 4 бита", "T4", 2), ("4B, 4 бита", "T4", 1)]:
        share = fitted_share if card == "A100" else T4_READ_SHARE["быстрое внимание"]
        weights, *_, cache = MODELS[model]
        window = (count * (CARDS[card][2] * 0.92 - 1) - weights) * 1e9 / cache
        gain = TWO_CARDS_GAIN if count == 2 else 1
        print(f"\n{model}, {count} x {card}: по памяти окно {window / 1000:.0f} тыс. токенов")
        if window > BOX + QUESTION + ANSWER:
            text = ask(model, card, BOX + QUESTION, 0, gain)
            cached = ask(model, card, QUESTION, BOX, gain)
            print(f"  весь текст: подготовки нет; вопрос {show(text)}, {QUESTIONS} вопросов {show(text * QUESTIONS)}")
            print(f"  кэш: подготовка {show(read_seconds(model, card, BOX, 0, share, gain))}; вопрос {show(cached)}, {QUESTIONS} вопросов {show(cached * QUESTIONS)}")
        fits_one = weights < CARDS[card][2] * 0.92 - 3
        gain = 1 if fits_one else gain
        parallel = count if fits_one else 1
        for name, new, cached in [("RAG", LETTERS + QUESTION, 0), ("картридж", QUESTION, CARTRIDGE), ("LoRA", QUESTION, 0)]:
            one = ask(model, card, new, cached, gain)
            print(f"  {name}: вопрос {show(one)}, {QUESTIONS} вопросов {show(one * QUESTIONS / parallel)}")
        if not fits_one:
            continue
        speed = generate_speed(model, card, share, memory_share, overhead) * count
        for budget, (answers, positions) in BUDGETS.items():
            generation = 1.05 * answers / speed  # 5% на загрузку и сохранение
            cartridge = 1.05 * positions / (train_speed(model, card, CARTRIDGE) * count)
            lora = 1.05 * positions / (train_speed(model, card, 0) * count)
            print(f"  подготовка, {budget}: диалоги {show(generation)} ({speed:.0f} ток/с), обучение картриджа {show(cartridge)}, обучение LoRA {show(lora)}; "
                  f"всего картридж {show(generation + cartridge)}, LoRA {show(generation + lora)}, оба на одних диалогах {show(generation + cartridge + lora)}")

    for name, share in T4_READ_SHARE.items():
        text, cached = ask("4B", "T4", BOX + QUESTION, 0, TWO_CARDS_GAIN), ask("4B", "T4", QUESTION, BOX, TWO_CARDS_GAIN)
        print(f"\n4B, две T4, {name}: весь текст {show(text)} на вопрос, {show(text * QUESTIONS)} на {QUESTIONS}; прочитать ящик в кэш {show(read_seconds('4B', 'T4', BOX, 0, share, TWO_CARDS_GAIN))}, ответ с кэшем {show(cached)}", end="")
    share = T4_READ_SHARE["быстрое внимание"]
    reading, over_cache, with_letters, dialog_speed = T4_MEASURED.values()
    text = reading + over_cache
    print(f"\n\n4B, две T4, по замеру: весь текст {show(text)} на вопрос, {show(text * QUESTIONS)} на {QUESTIONS}; кэш {show(over_cache * QUESTIONS)}; RAG {show(with_letters * QUESTIONS)}")
    for budget, (answers, positions) in BUDGETS.items():
        generation, cartridge, lora = (1.05 * seconds for seconds in (answers / dialog_speed, positions / (2 * train_speed("4B", "T4", CARTRIDGE)), positions / (2 * train_speed("4B", "T4", 0))))
        print(f"  {budget}: диалоги {show(generation)}, картридж всего {show(generation + cartridge)}, LoRA {show(generation + lora)}, оба {show(generation + cartridge + lora)}", end="\n" if budget == "проба" else "")
    print("\n\nсжать кэш ящика, одна карта:")
    for card, slower in SLOWER_THAN_H100.items():
        for name in COMPACTION:
            low, high = compaction_seconds(card, name)
            print(f"  {card}, {name}: {show(low)} - {show(high)}, три ящика {show(3 * low)} - {show(3 * high)}")
    print("\nпоиск для RAG, посчитать векторы всего ящика моделью на 0,6 млрд параметров:",
          ", ".join(f"{card} {show(2 * 0.6e9 * BOX / (CARDS[card][0] * share))}" for card in ("A100", "T4")))
