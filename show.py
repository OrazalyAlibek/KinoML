"""Сводка по журналу вызовов calls.jsonl: вызовы, исходы по шагам, токены, стоимость.

Запуск:
    py show.py                        # calls.jsonl рядом со скриптом
    py show.py путь/к/calls.jsonl
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent / "calls.jsonl"

# Ориентировочные цены, $ за 1 млн токенов (вход, выход). Сверяйте с прайсом провайдера.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
}
DEFAULT_PRICE = PRICES["gpt-4o-mini"]
LOCAL_HINTS = ("qwen", "llama", "gemma", "mistral", "phi", "deepseek")
MAIN_OUTCOMES = ("ok", "no_match", "invalid", "refusal", "length", "no_connection")
STEPS = ("filters", "choice")


def price_for(model: str) -> tuple[tuple[float, float], str]:
    """Цена модели и пометка, откуда она взята."""
    name = str(model).lower()
    if any(hint in name for hint in LOCAL_HINTS):
        return (0.0, 0.0), "локальная, бесплатно"
    matches = [key for key in PRICES if name.startswith(key)]
    if matches:
        return PRICES[max(matches, key=len)], "по прайсу"
    return DEFAULT_PRICE, "цена неизвестна, взята как у gpt-4o-mini"


def tokens_of(record: dict) -> tuple[int, int, int]:
    usage = record.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or prompt + completion)
    return prompt, completion, total


def cost_of(records: list[dict]) -> float:
    """Примерная стоимость записей журнала в долларах."""
    cost = 0.0
    for record in records:
        (price_in, price_out), _ = price_for(record.get("model", "?"))
        prompt, completion, _ = tokens_of(record)
        cost += prompt / 1_000_000 * price_in + completion / 1_000_000 * price_out
    return cost


def read_calls(path: Path) -> tuple[list[dict], int]:
    """Возвращает (записи, число битых строк)."""
    calls, broken = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            broken += 1
            continue
        if isinstance(record, dict):
            calls.append(record)
        else:
            broken += 1
    return calls, broken


def cut_by_code(calls: list[dict]) -> int:
    """Сколько запросов закончились на шаге filters: фильтры отсекли весь каталог."""
    count = 0
    for index, record in enumerate(calls):
        if record.get("step") != "filters" or record.get("outcome") != "ok":
            continue
        following = calls[index + 1] if index + 1 < len(calls) else {}
        same_request = (following.get("step") == "choice"
                        and following.get("request", {}).get("query") == record.get("request", {}).get("query"))
        if not same_request:
            count += 1
    return count


def fmt(number: int) -> str:
    return f"{number:,}".replace(",", " ")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else LOG_PATH
    if not path.is_file():
        print(f"Журнал {path} не найден. Сначала запустите kino.py или check.py.")
        return 1

    calls, broken = read_calls(path)
    print(f"Журнал: {path}")
    print(f"Вызовов: {len(calls)}" + (f" (битых строк пропущено: {broken})" if broken else ""))
    if not calls:
        return 0

    by_step: dict[str, list[dict]] = defaultdict(list)
    for record in calls:
        by_step[str(record.get("step") or "без пометки step")].append(record)
    for step in [*STEPS, *sorted(set(by_step) - set(STEPS))]:
        records = by_step.get(step)
        if not records:
            continue
        outcomes = Counter(str(record.get("outcome", "?")) for record in records)
        print(f"Шаг {step}: {len(records)} вызовов")
        for name in MAIN_OUTCOMES:
            print(f"  {name:<14} {outcomes.get(name, 0)}")
        for name, count in sorted(outcomes.items()):
            if name not in MAIN_OUTCOMES:
                print(f"  {name:<14} {count}")

    if by_step.get("filters"):
        print(f"Запросов, где фильтры отсекли весь каталог (без второго вызова): {cut_by_code(calls)}")
    rejected = [film_id for record in calls for film_id in record.get("rejected") or []]
    if rejected:
        top = ", ".join(f"{film_id} ×{count}" for film_id, count in Counter(rejected).most_common(5))
        print(f"Отклонено id кодом: {len(rejected)} ({top})")
    violations = [film_id for record in calls for film_id in record.get("filter_violations") or []]
    if violations:
        print(f"Нарушений фильтров поймано кодом: {len(violations)}")

    per_model: dict[str, list[dict]] = defaultdict(list)
    for record in calls:
        per_model[str(record.get("model", "?"))].append(record)
    totals = [tokens_of(record) for record in calls]
    without_usage = sum(1 for record in calls if not record.get("usage"))
    print(f"Токены: вход {fmt(sum(t[0] for t in totals))}, выход {fmt(sum(t[1] for t in totals))}, "
          f"всего {fmt(sum(t[2] for t in totals))}"
          + (f" (вызовов без usage: {without_usage})" if without_usage else ""))

    print("По моделям:")
    for model, records in sorted(per_model.items()):
        _, note = price_for(model)
        total = sum(tokens_of(record)[2] for record in records)
        print(f"  {model}: {len(records)} вызовов, {fmt(total)} токенов, ≈ ${cost_of(records):.4f} ({note})")
    print(f"Примерная стоимость: ≈ ${cost_of(calls):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
