import json
import logging
import re
import time
from typing import Any

import requests
from openai import OpenAI

from config import (
    DEEPSEEK_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_EDITOR_MODEL,
    OPENROUTER_MODEL,
    OPENROUTER_TIMEOUT_SECONDS,
    YANDEX_API_KEY,
    YANDEX_FOLDER_ID,
    YANDEX_MODEL,
    MIN_ARTICLE_WORDS,
    MAX_ARTICLE_WORDS,
)
from editorial_prompts import (
    EDITORIAL_SYSTEM,
    draft_prompt,
    final_editor_prompt,
    quality_auditor_prompt,
    repair_prompt,
    yandex_editor_prompt,
)
from quality_checker import check_article
from quota import reserve

log = logging.getLogger(__name__)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    return [text for item in value if (text := _as_text(item))]


def _extract(value: Any):
    if isinstance(value, dict):
        return value
    value = _as_text(value)
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I | re.S)
    try:
        return json.loads(value)
    except Exception:
        match = re.search(r"\{.*\}", value, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


def _clean_markdown_formatting(text: str) -> str:
    text = text or ""

    # 1) Распаковываем литеральные \n, \r, \t
    text = (
        text.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\r", "\n")
            .replace("\\t", " ")
    )

    # 2) Убираем горизонтальные разделители ---
    text = re.sub(r"(?m)^\s*---+\s*$", "", text)

    # 3) Убираем лишний подзаголовок «## Лид»
    text = re.sub(r"(?im)^#{1,6}\s+лид\s*$", "", text)

    # 4) Отрезаем «**Факт-чек**», если он просочился в тело статьи
    text = re.split(r"(?im)^\s*\*\*факт[\s\-‑–—]*чек[:\s]*\*\*.*$", text)[0]

    # 5) Убираем нумерацию в заголовках: ## 1. -> ##
    text = re.sub(r"(?m)^##\s+\d+[.)]\s*", "## ", text)

    # 6) Убираем редакционные «оговорки для читателя»
    disclaimers = [
        r"однако\s+наличие\s+сертификатов\s+в\s+данном\s+случае\s+следует\s+рассматривать\s+как\s+общую\s+рекомендацию,\s*а\s+не\s+подтвержд[её]нный\s+факт;?",
        r"информация\s+о\s+возможных\s+сборах[^.]*?представлена\s+как\s+общая\s+рекомендация,\s*а\s+не\s+как\s+подтвержд[её]нный\s+факт\.?",
        r"рассматривая\s+их\s+как\s+общую\s+рекомендацию,\s*а\s+не\s+подтвержд[её]нный\s+факт",
    ]
    for pattern in disclaimers:
        text = re.sub(pattern, "", text, flags=re.I)

    # 7) Нормализуем пробелы и пустые строки
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 8) Гарантируем пустую строку вокруг заголовков ##
    text = re.sub(r"(?m)^(#{1,6}\s+.+)$", "\n\\1\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _source_evidence(topic: dict) -> dict:
    return {
        "title": _as_text(topic.get("title")),
        "source": _as_text(topic.get("source")),
        "url": _as_text(topic.get("link")),
        "summary": _as_text(topic.get("summary")),
    }


def _normalize(data: Any, provider: str, model: str) -> dict:
    if not isinstance(data, dict):
        raise ValueError("AI вернул некорректную структуру")
    headline = _as_text(data.get("headline"))
    headlines = _as_string_list(data.get("headlines"))
    if headline and headline not in headlines:
        headlines.insert(0, headline)
    if not headline and headlines:
        headline = headlines[0]
    article = _as_text(data.get("article_markdown"))
    article = _clean_markdown_formatting(article)
    if not headline or not article:
        raise ValueError("AI не вернул обязательные поля статьи")

    allowed_categories = {"Куда поехать", "Где остановиться", "Маршруты", "Экономия", "Сравнения"}
    category = _as_text(data.get("category"))
    if category not in allowed_categories:
        category = "Куда поехать"
    try:
        commercial = max(0, min(10, int(float(data.get("commercial_intent", 5)))))
    except (TypeError, ValueError):
        commercial = 5

    result = {
        "headline": headline,
        "headlines": headlines[:5] or [headline],
        "category": category,
        "article_markdown": article,
        "fact_check": _as_string_list(data.get("fact_check")),
        "image_prompt": _as_text(data.get("image_prompt")),
        "source_urls": _as_string_list(data.get("source_urls")),
        "commercial_intent": commercial,
        "ai_provider": provider,
        "ai_model": model,
        "ai_stages": [f"{provider}:{model}"],
    }
    if isinstance(data.get("ai_quality_audit"), dict):
        result["ai_quality_audit"] = data["ai_quality_audit"]
    if isinstance(data.get("source_evidence"), dict):
        result["source_evidence"] = dict(data["source_evidence"])
    return result


def _merge_editor(original: dict, edited: dict, provider: str, model: str) -> dict:
    merged = dict(original)
    for key in (
        "headline", "headlines", "category", "article_markdown", "fact_check",
        "image_prompt", "source_urls", "commercial_intent",
    ):
        value = edited.get(key)
        if value not in (None, "", []):
            merged[key] = value
    normalized = _normalize(merged, provider, model)
    normalized["ai_stages"] = original.get("ai_stages", []) + [f"{provider}:{model}"]
    if "ai_quality_audit" in original:
        normalized["ai_quality_audit"] = original["ai_quality_audit"]
    return normalized


def _source_urls(topic: dict) -> list[str]:
    link = _as_text(topic.get("link"))
    return [link] if link.startswith(("http://", "https://")) else []


def _or_client(timeout: int | None = None):
    return OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://foundation-models.api.cloud.ru/v1",
        timeout=timeout or OPENROUTER_TIMEOUT_SECONDS,
        max_retries=0,
    )


def _or_call(model: str, messages: list[dict], temperature: float = 0.2):
    if not reserve():
        raise RuntimeError(
            "openrouter_free_tier_daily: shared D1 daily OpenRouter budget exhausted"
        )
    return _or_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        response_format={"type": "json_object"},
    )


def _actual_model(response, requested_model: str) -> str:
    return _as_text(getattr(response, "model", "")) or requested_model


def _is_openrouter_free_daily_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "free-models-per-day" in text
        or "openrouter_free_tier_daily" in text
        or ("rate limit exceeded" in text and "free" in text and "daily" in text)
    )
def _is_timeout_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in (
        "timeout", "timed out", "read timeout", "connect timeout",
        "deadline exceeded", "connection reset", "connection refused",
        "remotedisconnected", "remotedisconnect", "server disconnected",
    ))

def _openrouter_json(models: list[str], prompt: str, role: str, temperature: float, provider_name: str):
    errors = []
    unique_models = list(dict.fromkeys(m for m in models if m))
    for model_index, requested_model in enumerate(unique_models):
        if model_index > 0:
            time.sleep(2)
        timed_out = False
        for attempt in (1, 2):
            if timed_out:
                break
            try:
                retry_note = "" if attempt == 1 else (
                    "\n\nПОВТОР ПОСЛЕ ОШИБКИ ФОРМАТА: верни только один JSON-объект "
                    "без markdown, пояснений до/после JSON и без незакрытых строк."
                )
                response = _or_call(
                    requested_model,
                    [
                        {"role": "system", "content": EDITORIAL_SYSTEM},
                        {"role": "user", "content": prompt + retry_note},
                    ],
                    temperature,
                )
                actual_model = _actual_model(response, requested_model)
                parsed = _extract(response.choices[0].message.content or "")
                if not isinstance(parsed, dict):
                    raise ValueError("модель вернула не JSON")
                log.info(
                    "OpenRouter JSON OK role=%s requested=%s actual=%s attempt=%s",
                    role, requested_model, actual_model, attempt,
                )
                return parsed, requested_model, actual_model
            except Exception as exc:
                errors.append(f"{requested_model} attempt {attempt}: {exc}")
                log.warning(
                    "OpenRouter JSON failure role=%s requested=%s attempt=%s error=%s",
                    role, requested_model, attempt, exc,
                )
                if _is_openrouter_free_daily_limit(exc):
                    log.warning(
                        "OpenRouter hard daily free-tier limit for requested=%s; skipping retries and moving to fallback",
                        requested_model,
                    )
                    break
                if _is_timeout_error(exc):
                    timed_out = True
                    log.warning(
                        "Timeout on requested=%s attempt=%s; skipping remaining attempts for this model",
                        requested_model, attempt,
                    )
                    break
    raise RuntimeError(f"{role} недоступен: " + " | ".join(errors))


def _yandex_json(prompt: str, role: str, temperature: float = 0.12, max_tokens: int = 9000) -> dict:
    if not (YANDEX_API_KEY and YANDEX_FOLDER_ID):
        raise RuntimeError("Yandex AI не настроен: нужны YANDEX_API_KEY и YANDEX_FOLDER_ID")
    response = requests.post(
        "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
        headers={"Authorization": f"Api-Key {YANDEX_API_KEY}", "Content-Type": "application/json"},
        json={
            "modelUri": f"gpt://{YANDEX_FOLDER_ID}/{YANDEX_MODEL}",
            "completionOptions": {
                "stream": False,
                "temperature": temperature,
                "maxTokens": max_tokens,
            },
            "messages": [
                {"role": "system", "text": EDITORIAL_SYSTEM},
                {"role": "user", "text": prompt},
            ],
        },
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(f"YandexGPT error {response.status_code}: {response.text}")
    parsed = _extract(response.json()["result"]["alternatives"][0]["message"]["text"])
    if not isinstance(parsed, dict):
        raise ValueError(f"YandexGPT вернул некорректный JSON для роли: {role}")
    log.info("YandexGPT JSON OK role=%s model=%s", role, YANDEX_MODEL)
    return parsed


def _draft(topic: dict) -> dict:
    sources = _source_urls(topic)
    prompt = draft_prompt(topic, sources)
    try:
        if not OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY не задан")
        parsed, requested_model, actual_model = _openrouter_json(
            [DEEPSEEK_MODEL, OPENROUTER_MODEL],
            prompt,
            "Автор-аналитик",
            0.32,
            "DeepSeek/OpenRouter",
        )
        provider = "FixedFree/OpenRouter" if requested_model == DEEPSEEK_MODEL else "OpenRouter"
        data = _normalize(parsed, provider, actual_model)
    except Exception as exc:
        log.warning("DRAFT_FALLBACK provider=YandexGPT reason=%s", exc)
        parsed = _yandex_json(prompt, "Автор-аналитик", temperature=0.32)
        data = _normalize(parsed, "YandexGPT/WriterFallback", YANDEX_MODEL)
    data["source_urls"] = sources
    data["source_evidence"] = _source_evidence(topic)
    log.info(
        "DRAFT_OK headline=%r provider=%s model=%s source_summary_chars=%s",
        data.get("headline"), data.get("ai_provider"), data.get("ai_model"),
        len(data["source_evidence"].get("summary", "")),
    )
    return data


def _editor_input(data: dict) -> dict:
    keys = (
        "headline", "headlines", "category", "article_markdown", "fact_check",
        "image_prompt", "source_urls", "commercial_intent", "source_evidence",
        "ai_quality_audit",
    )
    return {key: data.get(key) for key in keys if key in data}


def _yandex_edit(data: dict) -> dict:
    prompt = (
        "Ты получил материал из редакционной очереди. Автор и использованные до тебя "
        "инструменты намеренно не раскрываются. Не пытайся определять авторство; "
        "проведи независимую профессиональную редактуру только по содержанию.\n\n"
        + yandex_editor_prompt(_editor_input(data))
    )
    parsed = _yandex_json(prompt, "Независимый выпускающий редактор", temperature=0.12)
    return _merge_editor(data, parsed, "YandexGPT/IndependentEditor", YANDEX_MODEL)


def _final_edit(data: dict, repair_notes: str = "") -> dict:
    prompt = final_editor_prompt(data, repair_notes)
    if OPENAI_API_KEY:
        client = OpenAI(api_key=OPENAI_API_KEY, timeout=120, max_retries=1)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "system", "content": EDITORIAL_SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0.08,
        )
        parsed = _extract(response.choices[0].message.content or "")
        if not isinstance(parsed, dict):
            raise ValueError("OpenAI вернул некорректный JSON")
        return _merge_editor(data, parsed, "OpenAI", OPENAI_MODEL)

    try:
        parsed, requested_model, actual_model = _openrouter_json(
            [OPENROUTER_EDITOR_MODEL, "openrouter/free"],
            prompt,
            "Финальный редактор",
            0.08,
            "OpenAI/OpenRouter",
        )
        return _merge_editor(data, parsed, "OpenAI/OpenRouter", actual_model)
    except Exception as exc:
        log.warning("FINAL_EDITOR_FALLBACK provider=YandexGPT reason=%s", exc)
        independent_prompt = (
            "Ты получил материал из редакционной очереди. Автор и предыдущие инструменты "
            "намеренно не раскрываются. Работай как независимый главный редактор.\n\n"
            + final_editor_prompt(_editor_input(data), repair_notes)
        )
        parsed = _yandex_json(independent_prompt, "Независимый финальный редактор", temperature=0.08)
        return _merge_editor(data, parsed, "YandexGPT/IndependentFinalEditor", YANDEX_MODEL)


def _audit_input(data: dict) -> dict:
    keys = (
        "headline", "headlines", "category", "article_markdown", "fact_check",
        "image_prompt", "source_urls", "commercial_intent", "source_evidence",
    )
    return {key: data.get(key) for key in keys if key in data}


def _yandex_quality_audit(data: dict) -> tuple[dict, str]:
    if not (YANDEX_API_KEY and YANDEX_FOLDER_ID):
        raise RuntimeError("Yandex quality-audit fallback недоступен: нужны YANDEX_API_KEY и YANDEX_FOLDER_ID")

    audit_data = _audit_input(data)
    prompt = (
        "РОЛЬ: независимый внешний аудитор качества туристического (тревел) материала. "
        "Ты НЕ участвовал в создании или редактуре этого текста и не должен предполагать, "
        "кто его писал или редактировал. Оцени только предъявленный материал и evidence. "
        "Не подтверждай предыдущие решения редактора; ищи реальные основания для PASS/REVISE/REJECT.\n\n"
        + quality_auditor_prompt(audit_data)
    )
    response = requests.post(
        "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
        headers={"Authorization": f"Api-Key {YANDEX_API_KEY}", "Content-Type": "application/json"},
        json={
            "modelUri": f"gpt://{YANDEX_FOLDER_ID}/{YANDEX_MODEL}",
            "completionOptions": {"stream": False, "temperature": 0.0, "maxTokens": 4000},
            "messages": [
                {"role": "system", "text": "Ты независимый аудитор. Верни только валидный JSON указанной схемы."},
                {"role": "user", "text": prompt},
            ],
        },
        timeout=120,
    )
    response.raise_for_status()
    parsed = _extract(response.json()["result"]["alternatives"][0]["message"]["text"])
    if not isinstance(parsed, dict):
        raise ValueError("Yandex quality-audit fallback вернул некорректный JSON")
    log.warning("QUALITY_AUDIT_FALLBACK provider=YandexGPT reason=openrouter_free_daily_limit model=%s", YANDEX_MODEL)
    return parsed, YANDEX_MODEL


def _quality_audit(data: dict) -> dict:
    audit_provider = "QualityAudit/OpenRouter"
    try:
        parsed, requested_model, actual_model = _openrouter_json(
            [OPENROUTER_EDITOR_MODEL, OPENROUTER_MODEL, "openrouter/free"],
            quality_auditor_prompt(_audit_input(data)),
            "Независимый quality auditor",
            0.0,
            audit_provider,
        )
    except Exception as exc:
        if not _is_openrouter_free_daily_limit(exc):
            raise
        log.warning(
            "OpenRouter account-wide free daily budget exhausted during quality audit; switching ONLY this audit to YandexGPT fallback"
        )
        parsed, actual_model = _yandex_quality_audit(data)
        audit_provider = "QualityAudit/YandexFallback"

    verdict = _as_text(parsed.get("verdict")).upper()
    try:
        total_score = int(float(parsed.get("total_score", 0)))
    except (TypeError, ValueError):
        total_score = 0
    audit = {
        "verdict": verdict if verdict in {"PASS", "REVISE", "REJECT"} else "REVISE",
        "total_score": max(0, min(100, total_score)),
        "scores": parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {},
        "blocking_issues": _as_string_list(parsed.get("blocking_issues")),
        "improvements": _as_string_list(parsed.get("improvements")),
        "fact_risks": _as_string_list(parsed.get("fact_risks")),
        "strengths": _as_string_list(parsed.get("strengths")),
        "auditor_model": actual_model,
        "auditor_provider": audit_provider,
    }
    data["ai_quality_audit"] = audit
    data["ai_stages"] = data.get("ai_stages", []) + [f"{audit_provider}:{actual_model}"]
    return audit


def _mechanical_quality_cleanup(data: dict) -> dict:
    """Fix only deterministic presentation defects without inventing facts."""
    text = _clean_markdown_formatting(_as_text(data.get("article_markdown")))
    headline = _as_text(data.get("headline"))

    replacements = [
        (r"\b100\s*%\b", "без абсолютной гарантии"),
        (r"\bгарантированно\b", "с оговорками"),
        (r"\bточно лучший\b", "может оказаться подходящим"),
        (r"\bсамый лучший\b", "один из подходящих вариантов"),
        (r"\bникогда\b", "как правило, не"),
        (r"\bвсегда\b", "обычно"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.I)
        headline = re.sub(pattern, replacement, headline, flags=re.I)

    heading_seen = 0
    lines = []
    normalized_headline = re.sub(r"\W+", " ", headline.lower()).strip()
    for line in text.splitlines():
        heading_match = re.match(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$", line)
        if heading_match:
            heading_text = heading_match.group(1).strip()
            if re.sub(r"\W+", " ", heading_text.lower()).strip() == normalized_headline:
                continue
            heading_seen += 1
            line = f"## {heading_text}" if heading_seen <= 8 else f"**{heading_text}**"
        lines.append(line)

    cleaned_text = "\n".join(lines).strip()
    deduped_blocks = []
    seen_paragraphs = set()
    for block in re.split(r"\n\s*\n", cleaned_text):
        stripped = block.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            deduped_blocks.append(stripped)
            continue
        norm = re.sub(r"\W+", " ", stripped.lower()).strip()
        if norm and norm in seen_paragraphs:
            continue
        if norm:
            seen_paragraphs.add(norm)
        deduped_blocks.append(stripped)

    data["article_markdown"] = "\n\n".join(deduped_blocks).strip()
    data["headline"] = headline.strip()
    return data


def _remove_unsupported_custom_topic_numbers(data: dict) -> dict:
    evidence = data.get("source_evidence") if isinstance(data.get("source_evidence"), dict) else {}
    if _as_text(evidence.get("source")) != "Тема, предложенная пользователем":
        return data

    allowed_text = f"{_as_text(evidence.get('title'))} {_as_text(evidence.get('summary'))}"
    allowed_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", allowed_text))
    text = _as_text(data.get("article_markdown"))
    changed = False
    cleaned_blocks = []
    for block in text.split("\n\n"):
        if block.lstrip().startswith("#"):
            cleaned_blocks.append(block)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", block.strip())
        kept = []
        for sentence in sentences:
            claim_text = re.sub(r"(?m)^\s*\d+[.)]\s*", "", sentence)
            numbers = set(re.findall(r"\d+(?:[.,]\d+)?", claim_text))
            if numbers and not numbers.issubset(allowed_numbers):
                changed = True
                continue
            kept.append(sentence)
        if kept:
            cleaned_blocks.append(" ".join(kept).strip())
    if changed:
        data["article_markdown"] = "\n\n".join(cleaned_blocks).strip()
        data["ai_stages"] = data.get("ai_stages", []) + ["Deterministic:unsupported-number-cleanup"]
    return data


def _source_free_final_rewrite(data: dict, topic: dict) -> dict:
    if _as_text(topic.get("source")) != "Тема, предложенная пользователем":
        return data
    payload = json.dumps(_editor_input(data), ensure_ascii=False)
    prompt = f"""РОЛЬ: независимый выпускающий редактор. Перепиши материал ЦЕЛИКОМ с чистого листа,
потому что точечное удаление неподтверждённых фактов нарушило связность.

Редакционное задание пользователя: {_as_text(topic.get("title"))}
Контекст задания: {_as_text(topic.get("summary"))}

ЖЁСТКИЕ УСЛОВИЯ:
- article_markdown содержит от 1050 до 1200 русских слов;
- ровно семь самостоятельных подзаголовков, каждый строго начинается с ##;
- направление/локация/сценарий поездки (если указаны в задании) явно заданы во вступлении и учитываются по всему тексту;
- отдельные разделы про планирование поездки, выбор жилья/направления/маршрута, сезонные особенности, ошибки и переплаты, практический чек-лист и вывод;
- каждый раздел добавляет новую практическую задачу, без повторения одного совета;
- чек-лист кратко задаёт порядок решения и не пересказывает абзацы дословно;
- никаких цифр, диапазонов, процентов, цен, сроков, технических характеристик, названий стандартов, операторов, приложений, льгот или правовых норм;
- никаких фраз «требует проверки», «уточнить источник», «факт не проверен»;
- можно использовать только общие качественные принципы и действия читателя;
- source_urls сохранить без изменений;
- верни только валидный JSON с полями headline, headlines, category, article_markdown,
  fact_check, image_prompt, source_urls, commercial_intent.

Предыдущая версия дана только для понимания темы; не копируй её структуру и повторы:
{payload}"""
    parsed = _yandex_json(prompt, "Независимый редактор связности", temperature=0.08)
    rewritten = _merge_editor(data, parsed, "YandexGPT/IndependentCoherenceEditor", YANDEX_MODEL)
    rewritten["source_urls"] = _source_urls(topic)
    rewritten["source_evidence"] = _source_evidence(topic)
    rewritten.pop("ai_quality_audit", None)
    return rewritten


def _repair(data: dict, topic: dict) -> dict:
    for attempt in range(1, 4):
        data = _mechanical_quality_cleanup(data)
        data = _remove_unsupported_custom_topic_numbers(data)
        deterministic = check_article(data, require_ai_audit=False)
        audit = _quality_audit(data)
        log.info(
            "REPAIR_CHECK attempt=%s deterministic_ok=%s score=%s words=%s headings=%s problems=%s audit_verdict=%s audit_score=%s blocking=%s",
            attempt,
            deterministic.get("ok"),
            deterministic.get("score"),
            deterministic.get("words"),
            deterministic.get("headings"),
            deterministic.get("problems"),
            audit.get("verdict"),
            audit.get("total_score"),
            audit.get("blocking_issues"),
        )
        if deterministic["ok"] and audit["verdict"] == "PASS" and audit["total_score"] >= 90 and not audit["blocking_issues"]:
            return data

        repair_input = _editor_input(data)
        prompt = repair_prompt(repair_input, deterministic["problems"], audit, attempt)
        try:
            parsed, requested_model, actual_model = _openrouter_json(
                [OPENROUTER_EDITOR_MODEL, OPENROUTER_MODEL, "openrouter/free"],
                prompt,
                "Senior rewrite editor",
                0.08,
                "Repair/OpenRouter",
            )
            data = _merge_editor(data, parsed, "Repair/OpenRouter", actual_model)
        except Exception as exc:
            log.warning("REWRITE_FALLBACK provider=YandexGPT reason=%s", exc)
            independent_prompt = (
                "Ты независимый старший редактор. Автор и предыдущие инструменты "
                "намеренно не раскрываются. Исправь материал только по указанным "
                "проблемам и не пытайся определять авторство.\n\n" + prompt
            )
            parsed = _yandex_json(independent_prompt, "Независимый старший редактор", temperature=0.08)
            data = _merge_editor(data, parsed, "YandexGPT/IndependentRewriteEditor", YANDEX_MODEL)
        data["source_urls"] = _source_urls(topic)
        data["source_evidence"] = _source_evidence(topic)
        data.pop("ai_quality_audit", None)

    data = _source_free_final_rewrite(data, topic)
    data = _mechanical_quality_cleanup(data)
    data = _remove_unsupported_custom_topic_numbers(data)
    _quality_audit(data)
    return data


def _russian_word_count(text: str) -> int:
    return len(re.findall(r"\b[\wЁёА-Яа-я-]+\b", text or "", flags=re.U))


def _fit_article_to_limits(data: dict) -> dict:
    text = _as_text(data.get("article_markdown"))
    if _russian_word_count(text) <= MAX_ARTICLE_WORDS:
        return data

    paragraphs = text.split("\n\n")
    protected = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s)")
    while _russian_word_count("\n\n".join(paragraphs)) > MAX_ARTICLE_WORDS:
        candidates = []
        for index, paragraph in enumerate(paragraphs):
            if protected.match(paragraph):
                continue
            sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
            if len(sentences) < 4:
                continue
            last = sentences[-1].strip()
            if not last:
                continue
            candidates.append((_russian_word_count(last), _russian_word_count(paragraph), index, sentences))
        if not candidates:
            break
        _, _, index, sentences = max(candidates)
        candidate_paragraphs = list(paragraphs)
        candidate_paragraphs[index] = " ".join(sentences[:-1]).strip()
        candidate_text = "\n\n".join(candidate_paragraphs)
        if _russian_word_count(candidate_text) < MIN_ARTICLE_WORDS:
            break
        paragraphs = candidate_paragraphs

    fitted = "\n\n".join(paragraphs).strip()
    if _russian_word_count(fitted) > MAX_ARTICLE_WORDS:
        raise ValueError(
            f"Статья превышает {MAX_ARTICLE_WORDS} слов и не может быть безопасно сокращена "
            "без удаления целых смысловых предложений"
        )
    data["article_markdown"] = fitted
    data["ai_stages"] = data.get("ai_stages", []) + ["Deterministic:final-length-fit"]
    return data


def _final_expand_article(data: dict, topic: dict) -> dict:
    """If article is shorter than MIN_ARTICLE_WORDS after repair, expand safely via LLM."""
    text = _as_text(data.get("article_markdown"))
    current_words = _russian_word_count(text)
    if current_words >= MIN_ARTICLE_WORDS + 30:
        return data

    target = MIN_ARTICLE_WORDS + 120
    payload = json.dumps(_editor_input(data), ensure_ascii=False)
    prompt = f"""РОЛЬ: выпускающий редактор. Статья получилась короче нужного объёма ({current_words} слов, нужно минимум {MIN_ARTICLE_WORDS}).

Расширь статью до {target} слов.

ЖЁСТКИЕ УСЛОВИЯ:
- НЕ добавляй новые факты, цифры, цены, даты, названия и статистику;
- Расширяй только за счёт:
  * более детальных объяснений «почему это важно» и «какой риск»;
  * практических сценариев проверки;
  * критериев сравнения вариантов;
  * типичных ошибок и оговорок;
- сохрани все текущие разделы ## и их порядок;
- можешь добавить один новый раздел с практическим чек-листом, если его нет;
- верни только валидный JSON с полями headline, headlines, category, article_markdown, fact_check, image_prompt, source_urls, commercial_intent.

ТЕКУЩАЯ СТАТЬЯ (JSON):
{payload}"""
    try:
        parsed = _yandex_json(prompt, "Расширение объёма", temperature=0.2)
        expanded = _merge_editor(data, parsed, "YandexGPT/Expander", YANDEX_MODEL)
        expanded["source_urls"] = _source_urls(topic)
        expanded["source_evidence"] = _source_evidence(topic)
        if _russian_word_count(expanded["article_markdown"]) > current_words:
            log.info(
                "FINAL_EXPAND_OK words_before=%s words_after=%s",
                current_words, _russian_word_count(expanded["article_markdown"]),
            )
            return expanded
    except Exception as exc:
        log.warning("FINAL_EXPAND_FAILED reason=%s", exc)
    return data


def generate_article(topic):
    sources = _source_urls(topic)
    if not sources:
        raise ValueError("Тема без реального URL источника не допускается в production")

    data = _draft(topic)
    data = _yandex_edit(data)
    data["source_urls"] = sources
    data["source_evidence"] = _source_evidence(topic)
    data = _final_edit(data)
    data["source_urls"] = sources
    data["source_evidence"] = _source_evidence(topic)
    data = _repair(data, topic)
    data["source_urls"] = sources
    data["source_evidence"] = _source_evidence(topic)
    data = _mechanical_quality_cleanup(data)
    data = _fit_article_to_limits(data)
    data = _final_expand_article(data, topic)
    data = _mechanical_quality_cleanup(data)
    _quality_audit(data)

    final_quality = check_article(data, require_ai_audit=True)
    if not final_quality["ok"]:
        details = list(final_quality.get("problems") or [])
        if not details:
            details = [
                f"Итоговый score ниже 90: {final_quality.get('score')}",
                *(final_quality.get("warnings") or []),
            ]
        raise ValueError("Материал не прошёл финальный professional quality gate: " + "; ".join(details))
    data.pop("source_evidence", None)
    return data


BASE_SYSTEM = EDITORIAL_SYSTEM
_article_prompt = lambda topic: draft_prompt(topic, _source_urls(topic))
_yandex_prompt = yandex_editor_prompt
_final_prompt = final_editor_prompt