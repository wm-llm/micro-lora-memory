"""Что дают 30, 100, 240 размеченных ответов: разброс оценки согласия судьи с человеком и ошибка поправки точности способа."""
import math

Z = 1.96  # 95%


def wilson(agree, n):
    """Интервал Уилсона для доли совпадений судьи с человеком."""
    middle = (agree + Z * Z / 2 / n) / (1 + Z * Z / n)
    half = Z * math.sqrt(agree * (1 - agree) / n + Z * Z / 4 / n / n) / (1 + Z * Z / n)
    return middle - half, middle + half


def correction_error(disagree, n):
    """Полуширина 95% интервала поправки: насколько судья в среднем завышает или занижает точность. Ошибки в обе стороны поровну, это худший случай."""
    return Z * math.sqrt(disagree / n)


def difference_error(disagree, n):
    """То же для разницы двух способов, если у каждого размечено n ответов: разбросы складываются."""
    return math.sqrt(2) * correction_error(disagree, n)


def judged(accuracy, keeps, rejects):
    """Какую точность покажет судья; keeps: доля верных ответов, которые он засчитал, rejects: доля неверных, которые забраковал."""
    return accuracy * keeps + (1 - accuracy) * (1 - rejects)


def corrected(score, keeps, rejects):
    """Точность после поправки на ошибки судьи: формула 5 из Lee et al., ICML 2026."""
    return (score + rejects - 1) / (keeps + rejects - 1)


def needed(disagree, half):
    """Сколько размеченных ответов нужно, чтобы поправка была не хуже ±half."""
    return math.ceil((Z / half) ** 2 * disagree)


if __name__ == "__main__":
    # два судьи оценивают одни и те же ответы; differ: доля ответов, где прав ровно один из них
    print("разница двух судей на 240 ответах:", ", ".join(f"прав ровно один в {differ:.0%} ответов: ±{correction_error(differ, 240) * 100:.1f}" for differ in (0.05, 0.10, 0.15)))
    for disagree in (0.05, 0.10):
        print(f"судья расходится с человеком в {disagree:.0%} ответов")
        for n in (30, 100, 240, 500):
            low, high = wilson(1 - disagree, n)
            print(f"  {n:4} ответов: согласие {low:.0%}-{high:.0%}, поправка ±{correction_error(disagree, n) * 100:.1f} пункта")
        print("  разница двух способов:", ", ".join(f"по {n} ответов ±{difference_error(disagree, n) * 100:.1f}" for n in (30, 100, 200, 400)))
        print("  нужно каждому из двух способов, чтобы различить 3 пункта:", 2 * needed(disagree, 0.03), " 5 пунктов:", 2 * needed(disagree, 0.05))
        print("  нужно для ±3 пунктов:", needed(disagree, 0.03), " для ±5:", needed(disagree, 0.05))
    print("поправка, судья засчитывает 95% верных и бракует 90% неверных:")
    for accuracy in (0.8, 0.4):
        score = judged(accuracy, 0.95, 0.90)
        print(f"  на деле {accuracy:.0%}, судья показал {score:.0%}, после поправки {corrected(score, 0.95, 0.90):.0%}")
