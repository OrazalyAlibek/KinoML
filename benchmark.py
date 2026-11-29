"""Сравнение двух моделей на queries.json: по 3 прогона, Markdown-таблица для README.md.

Для каждого прогона: доля пройденных запросов, чужие id до проверки кодом, нарушения
фильтров, среднее время на запрос и стоимость по токенам из calls.jsonl.

Запуск:
    py benchmark.py                                   # gpt-4o-mini и gpt-4o
    py benchmark.py --models gpt-4o-mini qwen3.5:4b   # вторая — локальная через Ollama
    py benchmark.py --runs 1

Локальные модели (qwen, llama, gemma…) идут на OLLAMA_BASE_URL
(по умолчанию http://localhost:11434/v1), остальные — на OpenAI по OPENAI_API_KEY.
"""

import argparse
import os
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv

from check import load_json, run_suite
from show import LOCAL_HINTS

PROJECT_DIR = Path(__file__).resolve().parent
MODELS = ["gpt-4o-mini", "gpt-4o"]
RUNS = 3
FATAL_PREFIXES = ("no_connection", "error_")


def is_local(model: str) -> bool:
    return any(hint in model.lower() for hint in LOCAL_HINTS)


def make_client(model: str) -> tuple[openai.OpenAI | None, str]:
    """Клиент для модели и пустая строка, либо (None, причина)."""
    if is_local(model):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        client = openai.OpenAI(base_url=base_url, api_key=os.getenv("OLLAMA_API_KEY", "ollama"))
        try:
            names = {item.id for item in client.with_options(timeout=5, max_retries=0).models.list()}
        except openai.OpenAIError as exc:
            return None, f"Ollama недоступна по адресу {base_url} ({type(exc).__name__})"
        if model not in names:
            return None, f"модель {model} не найдена в Ollama: выполните `ollama pull {model}`"
        return client, ""
    try:
        return openai.OpenAI(), ""
    except openai.OpenAIError:
        return None, "не задан OPENAI_API_KEY"


def fatal(stats: dict) -> bool:
    """Все запросы прогона упали на связи или ошибке API — дальше гонять бессмысленно."""
    outcomes = stats["outcomes"]
    failed = sum(count for name, count in outcomes.items() if name.startswith(FATAL_PREFIXES))
    return stats["total"] > 0 and failed == stats["total"]


def markdown(results: dict[str, list[dict]], total_queries: int) -> str:
    lines = [
        f"### Сравнение моделей ({total_queries} запросов, прогонов: "
        f"{max((len(runs) for runs in results.values()), default=0)})",
        "",
        "| Модель | Пройдено, % (среднее) | Мин–макс, % | Чужих id | Нарушений фильтров | "
        "Среднее время, с | Стоимость прогона, $ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, runs in results.items():
        if not runs:
            continue
        accuracy = [run["accuracy"] for run in runs]
        lines.append(
            f"| {model} | {sum(accuracy) / len(runs):.1f} | {min(accuracy):.1f}–{max(accuracy):.1f} | "
            f"{sum(run['foreign'] for run in runs) / len(runs):.1f} | "
            f"{sum(run['violations_caught'] for run in runs) / len(runs):.1f} | "
            f"{sum(run['avg_seconds'] for run in runs) / len(runs):.2f} | "
            f"{sum(run['cost'] for run in runs) / len(runs):.4f} |"
        )
    lines += [
        "",
        "Чужие id и нарушения фильтров — среднее за прогон; их ловит код до показа пользователю.",
        "",
        "| Модель | Прогон | Пройдено, % | Чужих id | Нарушений фильтров | Среднее время, с | Стоимость, $ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, runs in results.items():
        for number, run in enumerate(runs, 1):
            lines.append(
                f"| {model} | {number} | {run['accuracy']:.1f} | {run['foreign']} | "
                f"{run['violations_caught']} | {run['avg_seconds']:.2f} | {run['cost']:.4f} |"
            )
    return "\n".join(lines)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    os.chdir(PROJECT_DIR)  # calls.jsonl пишется рядом с проектом
    load_dotenv()
    parser = argparse.ArgumentParser(description="Сравнение двух моделей на queries.json")
    parser.add_argument("--models", nargs="+", default=MODELS, help=f"модели (по умолчанию {' '.join(MODELS)})")
    parser.add_argument("--runs", type=int, default=RUNS, help=f"прогонов на модель (по умолчанию {RUNS})")
    args = parser.parse_args()

    films = load_json("films.json")
    queries = load_json("queries.json")
    print(f"Запросов: {len(queries)}, фильмов: {len(films)}, моделей: {len(args.models)}, прогонов: {args.runs}")

    results: dict[str, list[dict]] = {}
    for model in args.models:
        client, problem = make_client(model)
        if client is None:
            print(f"\n{model}: пропущена — {problem}")
            continue
        results[model] = []
        for run in range(1, args.runs + 1):
            print(f"\n{model}, прогон {run}/{args.runs} …", flush=True)
            stats = run_suite(client, model, films, queries, verbose=False)
            results[model].append(stats)
            outcomes = ", ".join(f"{name} {count}" for name, count in stats["outcomes"].most_common())
            print(f"  пройдено {stats['passed']}/{stats['with_expect']} ({stats['accuracy']:.1f}%), "
                  f"чужих id {stats['foreign']}, нарушений фильтров {stats['violations_caught']}, "
                  f"{stats['avg_seconds']:.2f} с/запрос, ≈ ${stats['cost']:.4f}; исходы: {outcomes}")
            if fatal(stats):
                print(f"  все запросы упали ({outcomes}) — остальные прогоны {model} пропущены")
                break

    if not any(results.values()):
        print("\nНи одна модель не отработала — таблицы нет.")
        return 1
    print("\n" + "=" * 20 + " Markdown для README.md " + "=" * 20 + "\n")
    print(markdown(results, len(queries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
