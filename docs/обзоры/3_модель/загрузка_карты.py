"""Насколько занята карта на каждом этапе и сколько займёт полный прогон всех способов, если загрузить её лучше. Модель 4B без сжатия."""
from время_способов import (ANSWER, BOX, BUDGETS, CARDS, CARTRIDGE, LETTERS, MODELS, QUESTION, QUESTIONS, T4_MEASURED, T4_READ_SHARE, TRAIN_SPEED, TWO_CARDS_GAIN,
                            compaction_seconds, fit, generate_speed, read_seconds, show, train_speed, write_seconds)

MODEL = "4B"
BATCH = 64  # вопросов сразу
# допущения: диалоги, токенов в секунду; доля пика у учителя и на обучении; ответы всех способов на ящик, часов
CASES = {"осторожно": (2000, 0.35, 0.25, 0.6), "вероятно": (3300, 0.45, 0.42, 0.3), "предел": (4300, 0.55, 0.53, 0.17)}
SHORT_CHUNK, OWN_TOKENS = 1024, 400  # кусок ящика в запросе и своя часть диалога в среднем
TEXT_SAMPLE = 10  # столько вопросов «всего текста» меряем ради времени, остальные ответы берём у кэша
ALONE_SAMPLE = 30  # столько вопросов задаём по одному, чтобы измерить время ответа
BOXES, FULL_BOXES, LOAD = 3, 1, 0.25  # ящиков в пилоте, из них с полным обучением; загрузка модели и запуск, часов

_, share, memory_share, overhead = fit()
weights, params, _, _, cache = MODELS[MODEL]


def batch_seconds(card, new, cached, together, share, gain=1.0):
    """Ответить на together вопросов сразу; общий префикс из cached токенов хранится один раз, но читает его каждый вопрос."""
    read = together * read_seconds(MODEL, card, new, cached, share, gain)
    step = 3 * overhead + (weights * 1e9 + together * cache * (cached + new)) / (CARDS[card][1] * memory_share * gain) + 2 * params * together / (CARDS[card][0] * share * gain)
    return read + ANSWER * step


def plain(budget):
    """Секунды подготовки без оптимизаций: диалоги, картридж, LoRA."""
    answers, positions = BUDGETS[budget]
    return [1.05 * answers / generate_speed(MODEL, "A100", share, memory_share, overhead),
            *(1.05 * positions / train_speed(MODEL, "A100", prefix) for prefix in (CARTRIDGE, 0))]


def prepare_hours(budget, dialog_speed, teacher_share, train_share):
    """Часы карты по этапам: написать диалоги, посчитать вероятности учителя, обучить картридж, обучить LoRA."""
    layers, width = MODELS[MODEL][2:4]
    answers, positions = BUDGETS[budget]
    peak, attention = CARDS["A100"][0], 4 * layers * width
    teacher = answers * (2 * params + attention * (SHORT_CHUNK + OWN_TOKENS))
    train = [positions * (4 * params + 3 * attention * (prefix + OWN_TOKENS)) for prefix in (CARTRIDGE, 0)]
    return [1.05 * seconds / 3600 for seconds in (answers / dialog_speed, teacher / (peak * teacher_share), *(work / (peak * train_share) for work in train))]


def pilot_table(title, minutes, trial, full):
    """Итог пилота по строкам: один прогон, сколько прогонов, всего; часы. trial и full: диалоги, картридж, LoRA."""
    rows = [(name, value / 60, BOXES) for name, value in minutes.items() if name != "картридж и LoRA, ответы"]
    answers = minutes["картридж и LoRA, ответы"] / 60
    rows += [("диалоги, проба", trial[0], BOXES), ("обучить картридж, проба", trial[1], BOXES), ("обучить LoRA, проба", trial[2], BOXES),
             ("картридж и LoRA, ответы", answers, BOXES + FULL_BOXES),
             ("диалоги, добавить до полных", full[0] - trial[0], FULL_BOXES), ("обучить картридж, полностью", full[1], FULL_BOXES), ("обучить LoRA, полностью", full[2], FULL_BOXES),
             ("загрузка модели и запуск", LOAD, BOXES + FULL_BOXES)]
    print(f"\nитог пилота, {title}")
    for name, one, count in rows:
        print(f"  {name}: {show(one * 3600)} x {count} = {show(one * count * 3600)}")
    print(f"  всего {sum(one * count for _, one, count in rows):.1f} ч")


if __name__ == "__main__":
    one = 2 * params * ANSWER / write_seconds(MODEL, "A100", ANSWER, CARTRIDGE, memory_share, overhead) / CARDS["A100"][0]
    print(f"A100, доля пика умножений: ответ на один вопрос {one:.1%}, диалоги {2 * params * generate_speed(MODEL, 'A100', share, memory_share, overhead) / CARDS['A100'][0]:.0%}, "
          f"чтение {share:.0%}, обучение {TRAIN_SPEED['A100'] / CARDS['A100'][0]:.0%}")
    kinds = {"RAG": (LETTERS + QUESTION, 0), "кэш": (QUESTION, BOX), "картридж": (QUESTION, CARTRIDGE), "LoRA": (QUESTION, 0)}
    alone = {name: read_seconds(MODEL, "A100", new, cached, share) + write_seconds(MODEL, "A100", ANSWER, cached + new, memory_share, overhead) for name, (new, cached) in kinds.items()}
    text = read_seconds(MODEL, "A100", BOX, 0, share) + write_seconds(MODEL, "A100", ANSWER, BOX, memory_share, overhead)
    together = {name: batch_seconds("A100", new, cached, BATCH, share) / BATCH for name, (new, cached) in kinds.items()}
    for name in kinds:
        print(f"  {name}: {QUESTIONS} вопросов по одному {show(alone[name] * QUESTIONS)}, по {BATCH} сразу {show(together[name] * QUESTIONS)}")
    plain_answers = QUESTIONS * (text + sum(alone.values()))
    good_answers = TEXT_SAMPLE * text + ALONE_SAMPLE * sum(alone.values()) + QUESTIONS * sum(together.values())
    print(f"ответы всех способов без сжатого кэша на ящик: без оптимизаций {show(plain_answers)}, с ними {show(good_answers)}")

    print(f"ящик, все способы без сжатого кэша и улучшений: проба {show(plain_answers + sum(plain('проба')))}, полностью {show(plain_answers + sum(plain('полностью')))}")
    for name, (*speeds, answer_hours) in CASES.items():
        trial, full = prepare_hours("проба", *speeds), prepare_hours("полностью", *speeds)
        one_trial, one_full = sum(trial) + LOAD + answer_hours, sum(full) + LOAD + answer_hours
        # диалоги и учитель пробы входят в полные; после полного обучения заново отвечают только картридж и LoRA
        pilot = 3 * one_trial + one_full - sum(trial[:2]) - 0.7 * answer_hours
        print(f"{name}: ящик с пробой {one_trial:.1f} ч, полностью {one_full:.0f} ч; пилот {pilot:.0f} ч, на двух A100 {pilot / 2 * 1.07:.0f} ч")

    print("\nпо способам, один ящик, вариант «вероятно»")
    *speeds, _ = CASES["вероятно"]
    print(f"  весь текст, {TEXT_SAMPLE} вопросов: {show(TEXT_SAMPLE * text)}")
    for name in kinds:
        print(f"  {name}: {QUESTIONS} вопросов пачками и {ALONE_SAMPLE} по одному {show(QUESTIONS * together[name] + ALONE_SAMPLE * alone[name])}")
    for budget in BUDGETS:
        dialogs, teacher, cartridge, lora = prepare_hours(budget, *speeds)
        print(f"  {budget}: диалоги с вероятностями {dialogs + teacher:.1f} ч, обучить картридж {cartridge:.1f} ч, LoRA {lora:.1f} ч; "
              f"всего картридж {dialogs + teacher + cartridge:.1f} ч, LoRA {dialogs + teacher + lora:.1f} ч, оба {dialogs + teacher + cartridge + lora:.1f} ч")

    # средняя доля возможных умножений за всю работу над ящиком: полезные умножения / (пик * всё время)
    peak, attention = CARDS["A100"][0], 4 * MODELS[MODEL][2] * MODELS[MODEL][3]
    answers_ops = {name: QUESTIONS * peak * share * read_seconds(MODEL, "A100", new, 0 if name == "RAG" else cached, share) + QUESTIONS * ANSWER * 2 * params for name, (new, cached) in kinds.items()}
    text_ops = peak * share * read_seconds(MODEL, "A100", BOX, 0, share)
    print("\nсредняя занятость A100 умножениями, один ящик")
    for budget, (dialog_tokens, positions) in BUDGETS.items():
        train_ops = sum(positions * (4 * params + 3 * attention * (prefix + OWN_TOKENS)) for prefix in (CARTRIDGE, 0))
        teacher_ops = dialog_tokens * (2 * params + attention * (SHORT_CHUNK + OWN_TOKENS))
        work = dialog_tokens * 2 * params + train_ops + sum(answers_ops.values())
        before = (work + QUESTIONS * text_ops) / (peak * (plain_answers + sum(plain(budget))))
        after = {}
        for name, (*case_speeds, answer_hours) in CASES.items():
            hours = sum(prepare_hours(budget, *case_speeds)) + 0.25 + answer_hours
            after[name] = (work + teacher_ops + (TEXT_SAMPLE + 1) * text_ops) / (peak * hours * 3600)
        print(f"  {budget}: без оптимизации {before:.0%}, с оптимизацией", ", ".join(f"{name} {value:.0%}" for name, value in after.items()))
    print(f"  диалоги с оптимизацией {speeds[0] * 2 * params / peak:.0%}, учитель {speeds[1]:.0%}, обучение {speeds[2]:.0%}")

    # две T4 вместе: чтение ящика, ответы по одному и диалоги измерены, ответы пачками и обучение посчитаны
    reading, over_cache, with_letters, dialog_speed = T4_MEASURED.values()
    t4_share, t4_batch = T4_READ_SHARE["быстрое внимание"], 32  # больше 32 вопросов рядом с ящиком не помещается
    t4_kinds = {"одно письмо": (508 + QUESTION, 0), **kinds}
    pack = {name: batch_seconds("T4", new, cached, t4_batch, t4_share, TWO_CARDS_GAIN) / t4_batch * QUESTIONS for name, (new, cached) in t4_kinds.items()}
    single = {"одно письмо": with_letters, "RAG": with_letters, "кэш": over_cache, "картридж": with_letters, "LoRA": with_letters}
    print("\nдве T4, один ящик")
    print(f"  весь текст: {QUESTIONS} вопросов {show(QUESTIONS * (reading + over_cache))}, {TEXT_SAMPLE} вопросов {show(TEXT_SAMPLE * (reading + over_cache))}")
    for name in t4_kinds:
        print(f"  {name}: по одному {show(QUESTIONS * single[name])}, пачками и {ALONE_SAMPLE} по одному {show(pack[name] + ALONE_SAMPLE * single[name] + (reading if name == 'кэш' else 0))}")
    t4_hours = {}
    for budget, (dialog_tokens, positions) in BUDGETS.items():
        dialogs, cartridge, lora = (1.05 * seconds / 3600 for seconds in (dialog_tokens / dialog_speed, positions / (2 * train_speed(MODEL, "T4", CARTRIDGE)), positions / (2 * train_speed(MODEL, "T4", 0))))
        t4_hours[budget] = dialogs, cartridge, lora
        print(f"  {budget}: диалоги {dialogs:.1f} ч, обучить картридж {cartridge:.1f} ч, LoRA {lora:.1f} ч; картридж всего {dialogs + cartridge:.0f} ч, LoRA {dialogs + lora:.0f} ч, оба {dialogs + cartridge + lora:.0f} ч")
    three_trials, one_full = 3 * sum(t4_hours["проба"]), sum(t4_hours["полностью"]) - t4_hours["проба"][0]
    print(f"  только подготовка: три ящика с пробой {three_trials:.0f} ч, ещё и полное обучение {three_trials + one_full:.0f} ч; недель квоты по 30 ч: {three_trials / 30:.0f} и {(three_trials + one_full) / 30:.0f}")

    def answers_minutes(pack_of, single_of, reading_seconds, text_seconds):
        """Минуты ответов на один ящик: 300 вопросов пачками и 30 по одному."""
        both = {name: (pack_of[name] + ALONE_SAMPLE * single_of[name]) / 60 for name in pack_of}
        return {"без писем и с одним нужным письмом": both["LoRA"] + both["одно письмо"], "RAG, простой и сильный": 2 * both["RAG"],
                "кэш целиком": both["кэш"] + reading_seconds / 60, "весь текст, 10 вопросов": TEXT_SAMPLE * text_seconds / 60,
                "картридж и LoRA, ответы": both["картридж"] + both["LoRA"]}

    letter = t4_kinds["одно письмо"]
    alone["одно письмо"] = read_seconds(MODEL, "A100", *letter, share) + write_seconds(MODEL, "A100", ANSWER, sum(letter), memory_share, overhead)
    a100_pack = {name: batch_seconds("A100", new, cached, BATCH, share) / BATCH * QUESTIONS for name, (new, cached) in t4_kinds.items()}
    trial, full = ((hours[0] + hours[1], *hours[2:]) for hours in (prepare_hours(budget, *speeds) for budget in ("проба", "полностью")))
    pilot_table("одна A100, вариант «вероятно», без сжатого кэша", answers_minutes(a100_pack, alone, read_seconds(MODEL, "A100", BOX, 0, share), text), trial, full)
    pilot_table("две T4, без сжатого кэша", answers_minutes(pack, single, reading, reading + over_cache), t4_hours["проба"], t4_hours["полностью"])
    for title, card, cards, answers in (("одна A100", "A100", 1, a100_pack["картридж"] + ALONE_SAMPLE * alone["картридж"]), ("две T4, части поровну", "T4", 2, pack["картридж"] + ALONE_SAMPLE * single["картридж"])):
        low, high = (seconds / cards + answers for seconds in compaction_seconds(card, "HighestAttnKeys"))
        print(f"\nсжатый кэш (HighestAttnKeys) вместе с ответами, {title}: {show(low)} - {show(high)}, {BOXES} ящика {show(BOXES * low)} - {show(BOXES * high)}")
    # сколько часов пилота на A100 экономит каждая оптимизация: было, стало
    before = {budget: [seconds / 3600 for seconds in plain(budget)] for budget in BUDGETS}
    a100 = answers_minutes(a100_pack, alone, 0, 0)
    one_by_one = QUESTIONS * (2 * alone["RAG"] + alone["кэш"] + alone["картридж"] + alone["LoRA"] + alone["LoRA"] + alone["одно письмо"]) / 3600
    in_packs = sum(a100.values()) / 60
    trained = lambda hours: BOXES * hours["проба"] + FULL_BOXES * hours["полностью"]
    dialogs_all = lambda first, whole: (BOXES - FULL_BOXES) * first + FULL_BOXES * whole  # полные диалоги включают пробные
    steps = {"весь текст: 10 вопросов вместо 300": (BOXES * QUESTIONS * text / 3600, BOXES * TEXT_SAMPLE * text / 3600),
             "ответы пачками, по одному только 30": (BOXES * one_by_one, BOXES * in_packs),
             "диалоги: короткие куски, большие пачки, вероятности отдельным проходом": (dialogs_all(before["проба"][0], before["полностью"][0]), dialogs_all(trial[0], full[0])),
             "обучение: компиляция и быстрое внимание": (trained({b: sum(before[b][1:]) for b in BUDGETS}), trained({"проба": sum(trial[1:]), "полностью": sum(full[1:])}))}
    print("\nчто экономят оптимизации, весь пилот, одна A100")
    for name, (was, now) in steps.items():
        print(f"  {name}: {was:.1f} -> {now:.1f} ч, минус {was - now:.1f} ч")
    print(f"  сумма: {sum(was for was, _ in steps.values()):.1f} -> {sum(now for _, now in steps.values()):.1f} ч; не меняются запуск {LOAD * (BOXES + FULL_BOXES):.0f} ч и сжатый кэш")
    print(f"  одни диалоги на картридж и LoRA вместо двух наборов: минус {dialogs_all(trial[0], full[0]):.1f} ч")
    # если учить кодом авторов картриджей как есть: Compaction (2602.16284), таблица 5 и график времени, Qwen3-4B, одна H100: миллионы токенов и часы
    tokens = sum(count * BUDGETS[budget][1] for budget, count in (("проба", BOXES), ("полностью", FULL_BOXES)))
    ours = [positions / 3600 / hours / 1.0 for positions, hours in ((BUDGETS["проба"][1], trial[1]), (BUDGETS["проба"][1], trial[2]))]
    print(f"\nобучение пилота: {tokens / 1e6:.0f} млн токенов на способ; наш расчёт {ours[0]:.0f} и {ours[1]:.0f} токенов в секунду, {trained({'проба': sum(trial[1:]), 'полностью': sum(full[1:])}):.0f} ч")
    for name, low, high, hours in (("статья 7 тыс. токенов", 25e6, 30e6, 4.84), ("текст 60 тыс. токенов", 100e6, 150e6, 15)):
        speeds_seen = [amount / hours / 3600 for amount in (low, high)]
        print(f"  замер кода картриджей, {name}: {speeds_seen[0]:.0f}-{speeds_seen[1]:.0f} токенов в секунду на H100; картридж и LoRA пилота {2 * tokens / speeds_seen[1] / 3600:.0f}-{2 * tokens / speeds_seen[0] / 3600:.0f} ч H100")
    print(f"подбор: ещё две скорости обучения картриджу и LoRA на пробе, A100: {show(2 * (trial[1] + trial[2]) * 3600)}")
