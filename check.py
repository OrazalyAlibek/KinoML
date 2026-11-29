"""Прогон queries.json через pick() (уровень Rare) и подробный отчёт.

Запрос пройден, если:
- expect.no_match → исход no_match;
- expect.must → исход ok, в ответе есть хотя бы один id из must и нет ни одного из forbid;
- и ни один фильм ответа не нарушает фильтров, извлечённых на шаге filters
  (хронометраж, годы, языки, жанры).

Запуск:
    py check.py                       # модель gpt-4o-mini
    py check.py --model qwen3.5:4b    # другая модель (например, через OPENAI_BASE_URL)
    py check.py --quiet               # без списка фильмов по каждому запросу
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import openai
from dotenv import load_dotenv

import kino
from kino import Filters, matches_filters, pick
from show import cost_of, tokens_of

PROJECT_DIR = Path(__file__).resolve().parent
MODEL = "gpt-4o-mini"


def load_json(name: str):
    return json.loads((PROJECT_DIR / name).read_text(encoding="utf-8"))


def evaluate(expect: dict, outcome: str, ids: list[str]) -> bool:
    """no_match — по исходу; must — исход ok и хотя бы один id в ответе; forbid — ни одного."""
    if expect.get("no_match"):
        return outcome == "no_match"
    if outcome != "ok":
        return False
    must = expect.get("must") or []
    forbid = expect.get("forbid") or []
    if must and not any(film_id in ids for film_id in must):
        return False
    return not any(film_id in ids for film_id in forbid)


def log_size() -> int:
    try:
        return Path(kino.LOG_PATH).stat().st_size
    except OSError:
        return 0


def read_new_records(offset: int) -> tuple[list[dict], int]:
    """Записи calls.jsonl, дописанные после позиции offset, и новая позиция."""
    try:
        with open(kino.LOG_PATH, "rb") as log:
            log.seek(offset)
            data = log.read()
    except OSError:
        return [], offset
    records = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records, offset + len(data)


def last_step(records: list[dict], step: str) -> dict:
    return next((record for record in reversed(records) if record.get("step") == step), {})


def run_suite(client, model: str, films: list[dict], queries: list[dict], *, verbose: bool = True) -> dict:
    """Прогоняет все запросы и возвращает статистику (её же использует benchmark.py)."""
    catalog = {film["id"]: film for film in films}
    stats = {
        "model": model, "total": len(queries), "with_expect": 0, "passed": 0,
        "outcomes": Counter(), "foreign": 0, "other_rejected": 0,
        "violations_caught": 0, "violations_final": 0, "cut_by_code": 0,
        "seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0,
        "failed": [],
    }
    offset = log_size()

    for number, query in enumerate(queries, 1):
        text = query["query"]
        if verbose:
            print(f"\n[{number}/{len(queries)}] {text}")
        started = time.perf_counter()
        output = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with output:
            outcome, ids = pick(client, model, text, films)
        stats["seconds"] += time.perf_counter() - started
        stats["outcomes"][outcome] += 1

        records, offset = read_new_records(offset)
        filters_record, choice_record = last_step(records, "filters"), last_step(records, "choice")
        try:
            filters = Filters.model_validate(filters_record.get("filters") or {})
        except ValueError:
            filters = Filters()
        rejected = choice_record.get("rejected") or []
        foreign = [film_id for film_id in rejected if film_id not in catalog]
        caught = choice_record.get("filter_violations") or []
        final = [film_id for film_id in ids if film_id in catalog and not matches_filters(catalog[film_id], filters)]
        stats["foreign"] += len(foreign)
        stats["other_rejected"] += len(rejected) - len(foreign)
        stats["violations_caught"] += len(caught)
        stats["violations_final"] += len(final)
        if filters_record and not choice_record and outcome == "no_match":
            stats["cut_by_code"] += 1
        for record in records:
            prompt, completion, _ = tokens_of(record)
            stats["prompt_tokens"] += prompt
            stats["completion_tokens"] += completion
        stats["cost"] += cost_of(records)

        expect = query.get("expect") or {}
        passed = None
        if expect:
            stats["with_expect"] += 1
            passed = evaluate(expect, outcome, ids) and not final
            if passed:
                stats["passed"] += 1
            else:
                stats["failed"].append({"number": number, "query": text, "outcome": outcome,
                                        "ids": ids, "expect": expect, "violations": final})
        if verbose:
            _print_query(filters_record, choice_record, len(films), outcome, ids, passed,
                         expect, foreign, caught, final)

    stats["accuracy"] = 100 * stats["passed"] / stats["with_expect"] if stats["with_expect"] else 0.0
    stats["avg_seconds"] = stats["seconds"] / len(queries) if queries else 0.0
    return stats


def _print_query(filters_record, choice_record, catalog_size, outcome, ids, passed, expect, foreign, caught, final):
    if filters_record.get("outcome") == "ok":
        found = filters_record.get("filters") or {}
        shown = ", ".join(f"{key}={value}" for key, value in found.items()) or "нет"
        left = len(choice_record.get("request", {}).get("catalog_ids", [])) if choice_record else 0
        tail = "" if choice_record else " — второй вызов не нужен"
        print(f"  Фильтры: {shown} → осталось {left} из {catalog_size}{tail}")
    elif filters_record:
        print(f"  Фильтры не извлечены ({filters_record.get('outcome')}), выбор по всему каталогу")
    if foreign:
        print(f"  Чужие id отклонены кодом: {', '.join(foreign)}")
    if caught:
        print(f"  Нарушают фильтры, отсечены кодом: {', '.join(caught)}")
    if final:
        print(f"  В ответе нарушения фильтров: {', '.join(final)}")
    if passed is None:
        print(f"  Исход: {outcome} (ожиданий нет)")
    elif passed:
        print(f"  ПРОЙДЕН: исход {outcome}, ids {ids}")
    else:
        print(f"  НЕ ПРОЙДЕН: исход {outcome}, ids {ids}, ожидалось {expect}")


def print_report(stats: dict) -> None:
    outcomes = stats["outcomes"]
    print("\n=========== ИТОГ ===========")
    print(f"Модель: {stats['model']}, запросов: {stats['total']}")
    print(f"Accuracy: {stats['passed']} из {stats['with_expect']} = {stats['accuracy']:.1f}%")
    print(f"Исходы: ok {outcomes['ok']}, no_match {outcomes['no_match']}, invalid {outcomes['invalid']}")
    others = {name: count for name, count in outcomes.items() if name not in ("ok", "no_match", "invalid")}
    if others:
        print("Другие исходы: " + ", ".join(f"{name} {count}" for name, count in sorted(others.items())))
    print(f"Чужих id до проверки кодом: {stats['foreign']}")
    if stats["other_rejected"]:
        print(f"Повторов, лишних и неподходящих id отклонено кодом: {stats['other_rejected']}")
    print(f"Нарушений фильтров: предложено моделью и отсечено кодом {stats['violations_caught']}, "
          f"осталось в ответах {stats['violations_final']}")
    print(f"Запросов, где фильтры кодом отсекли весь каталог: {stats['cut_by_code']}")
    print(f"Среднее время на запрос: {stats['avg_seconds']:.2f} с")
    print(f"Токены: вход {stats['prompt_tokens']}, выход {stats['completion_tokens']}, "
          f"стоимость ≈ ${stats['cost']:.4f}")
    if stats["failed"]:
        print("Не прошли:")
        for item in stats["failed"]:
            print(f"  {item['number']}. {item['query']} — исход {item['outcome']}, ids {item['ids']}, "
                  f"ожидалось {item['expect']}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    os.chdir(PROJECT_DIR)  # calls.jsonl пишется рядом с проектом
    load_dotenv()
    parser = argparse.ArgumentParser(description="Проверка Киноманьяка на queries.json")
    parser.add_argument("--model", default=MODEL, help=f"модель (по умолчанию {MODEL})")
    parser.add_argument("--quiet", action="store_true", help="не печатать фильмы по каждому запросу")
    args = parser.parse_args()

    films = load_json("films.json")
    queries = load_json("queries.json")
    catalog_ids = {film["id"] for film in films}
    for number, query in enumerate(queries, 1):
        expect = query.get("expect") or {}
        for key in ("must", "forbid"):
            for film_id in expect.get(key) or []:
                if film_id not in catalog_ids:
                    print(f"ВНИМАНИЕ: запрос {number}: {key} содержит {film_id}, его нет в films.json")

    try:
        client = openai.OpenAI()
    except openai.OpenAIError:
        print("Не задан OPENAI_API_KEY: скопируйте .env.example в .env и впишите ключ.")
        return 2

    print(f"Модель: {args.model}. Фильмов в каталоге: {len(films)}. Запросов: {len(queries)}.")
    stats = run_suite(client, args.model, films, queries, verbose=not args.quiet)
    print_report(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
