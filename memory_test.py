"""Пункт 10: что модель «помнит» о фильмах без каталога.

Модели дают только название и страну фильма (без года, минут и описания),
просят назвать год выхода и длительность, а ответ сверяют с films.json.
По умолчанию берутся 5 казахстанских и 5 прочих фильмов каталога.

Запуск:
    py memory_test.py                     # модель gpt-4o-mini
    py memory_test.py --model qwen3.5:4b
"""

import argparse
import json
import os
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

PROJECT_DIR = Path(__file__).resolve().parent
MODEL = "gpt-4o-mini"
FILMS_TOTAL = 10

SYSTEM_PROMPT = (
    "Ты киновед. Отвечай по памяти: год выхода фильма и его длительность в минутах. "
    "Если не уверен, всё равно назови самые вероятные значения."
)


class FilmFacts(BaseModel):
    year: int = Field(description="год выхода фильма")
    minutes: int = Field(description="длительность фильма в минутах")


def select_films(films: list[dict], total: int = FILMS_TOTAL) -> list[dict]:
    """Половина — казахстанские фильмы, остальное — прочие, в порядке каталога."""
    kazakh = [film for film in films if "Казахстан" in film.get("countries", [])]
    other = [film for film in films if film not in kazakh]
    chosen = kazakh[: total // 2]
    return chosen + other[: total - len(chosen)]


def ask(client, model: str, film: dict) -> tuple[FilmFacts | None, str, int]:
    """Возвращает (ответ или None, пометка об ошибке, потрачено токенов)."""
    countries = ", ".join(film.get("countries", [])) or "страна неизвестна"
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Фильм «{film['title']}» ({countries}). Год выхода и длительность в минутах?"},
        ],
        "response_format": FilmFacts,
    }
    if "qwen" in model.lower():
        kwargs["reasoning_effort"] = "none"
    try:
        completion = client.chat.completions.parse(**kwargs)
    except openai.APIConnectionError:
        return None, "no_connection", 0
    except openai.APIStatusError as exc:
        return None, f"error_{exc.status_code}", 0
    except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError, ValidationError):
        return None, "invalid", 0

    usage = getattr(completion, "usage", None)
    tokens = getattr(usage, "total_tokens", 0) or 0
    message = completion.choices[0].message
    if message.refusal:
        return None, "refusal", tokens
    if message.parsed is None:
        return None, "invalid", tokens
    return message.parsed, "", tokens


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    os.chdir(PROJECT_DIR)
    load_dotenv()
    parser = argparse.ArgumentParser(description="Опыт с памятью модели: год и минуты без каталога")
    parser.add_argument("--model", default=MODEL, help=f"модель (по умолчанию {MODEL})")
    model = parser.parse_args().model

    films = json.loads(Path("films.json").read_text(encoding="utf-8"))
    try:
        client = openai.OpenAI()
    except openai.OpenAIError:
        print("Не задан OPENAI_API_KEY: скопируйте .env.example в .env и впишите ключ.")
        return 2

    chosen = select_films(films)
    print(f"Модель: {model}. Фильмов: {len(chosen)}. Каталог модели НЕ передаётся.\n")
    year_errors = minutes_errors = films_wrong = no_answer = tokens_sum = 0

    for number, film in enumerate(chosen, 1):
        facts, problem, tokens = ask(client, model, film)
        tokens_sum += tokens
        print(f"{number:>2}. {film['title']} ({', '.join(film.get('countries', []))})")
        print(f"    эталон: {film['year']} г., {film['minutes']} мин")
        if facts is None:
            no_answer += 1
            print(f"    модель: нет ответа ({problem})")
            continue
        year_ok = facts.year == film["year"]
        minutes_ok = facts.minutes == film["minutes"]
        year_errors += not year_ok
        minutes_errors += not minutes_ok
        films_wrong += not (year_ok and minutes_ok)
        year_note = "✓" if year_ok else f"✗ ({facts.year - film['year']:+d})"
        minutes_note = "✓" if minutes_ok else f"✗ ({facts.minutes - film['minutes']:+d})"
        print(f"    модель: {facts.year} г. {year_note}, {facts.minutes} мин {minutes_note}")

    answered = len(chosen) - no_answer
    print("\n=========== ИТОГ ===========")
    print(f"Ответов получено: {answered} из {len(chosen)}")
    print(f"Расхождений всего: {year_errors + minutes_errors} "
          f"(год: {year_errors}, минуты: {minutes_errors})")
    print(f"Фильмов хотя бы с одной ошибкой: {films_wrong} из {answered}")
    print(f"Токенов потрачено: {tokens_sum}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
