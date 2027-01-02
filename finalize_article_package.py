from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv()

from cloud_sync import query
from document_packager import MAX_APPROVED_IMAGES, MIN_APPROVED_IMAGES, build_article_package
from telegram_notify import send_document


# Страны/города -> предложный падеж для подписей ("в Таиланде", "на Пхукете", ...)
_PLACE_IN = {
    "таиланд": "в Таиланде",
    "пхукет": "на Пхукете",
    "паттайя": "в Паттайе",
    "бангкок": "в Бангкоке",
    "самуи": "на Самуи",
    "краби": "в Краби",
    "пхи-пхи": "на Пхи-Пхи",
    "вьетнам": "во Вьетнаме",
    "нячанг": "в Нячанге",
    "муйне": "в Муйне",
    "фантьет": "в Фантьете",
    "турция": "в Турции",
    "анталья": "в Анталье",
    "стамбул": "в Стамбуле",
    "бодрум": "в Бодруме",
    "египет": "в Египте",
    "хургада": "в Хургаде",
    "шарм-эш-шейх": "в Шарм-эш-Шейхе",
    "оаэ": "в ОАЭ",
    "дубай": "в Дубае",
    "абу-даби": "в Абу-Даби",
    "сочи": "в Сочи",
    "красная поляна": "в Красной Поляне",
    "крым": "в Крыму",
    "москва": "в Москве",
    "санкт-петербург": "в Санкт-Петербурге",
    "казань": "в Казани",
    "бали": "на Бали",
    "индонезия": "в Индонезии",
    "грузия": "в Грузии",
    "тбилиси": "в Тбилиси",
    "армения": "в Армении",
    "ереван": "в Ереване",
    "казахстан": "в Казахстане",
    "алматы": "в Алматы",
    "хорватия": "в Хорватии",
    "дубровник": "в Дубровнике",
    "италия": "в Италии",
    "испания": "в Испании",
    "греция": "в Греции",
    "кипр": "на Кипре",
    "черногория": "в Черногории",
    "швейцария": "в Швейцарии",
}

_SCENE_MARKERS = (
    "Hero travel photo:",
    "Hero travel view:",
    "Accommodation scene in",
    "Accommodation scene",
    "Hotel or accommodation scene",
    "Resort buffet terrace scene",
    "Local street or transport scene",
    "Local street, promenade or landmark view",
    "Tourist planning scene",
    "Practical tourist scene",
    "Travel preparation scene",
    "Traveler checking weather forecast",
    "Pharmacy or first-aid kit",
    "Bank cards and cash",
    "Street scene with local transport",
    "Scene featuring",
)


def _find_batch_folder(root: Path, batch_id: int) -> Path:
    matches = [p for p in root.rglob(f'batch_{batch_id}') if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f'batch_{batch_id} not found under {root}')
    return matches[0]


def _article_day(created_at: str) -> str:
    raw = (created_at or '').strip()
    if raw:
        try:
            dt = datetime.fromisoformat(raw.replace('Z', '+00:00'))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(ZoneInfo('Europe/Moscow')).date().isoformat()
        except Exception:
            pass
    return datetime.now(timezone.utc).astimezone(ZoneInfo('Europe/Moscow')).date().isoformat()


def _subject_label(headline: str) -> str:
    text = (headline or '').strip()
    text = re.split(r'[:?—|]', text, maxsplit=1)[0].strip()
    text = re.sub(r'^(куда поехать|где остановиться|обзор|гид)\s+', '', text, flags=re.I).strip()
    return text[:90] or 'Направление из материала'


def _detect_place_in(text: str, headline: str = "") -> str:
    h = (headline or "").lower()
    for ru, phrase in _PLACE_IN.items():
        if ru in h:
            return phrase
    t = (text or "").lower()
    counts = {}
    for ru, phrase in _PLACE_IN.items():
        c = t.count(ru)
        if c:
            counts[phrase] = c
    if not counts:
        return ""
    best_phrase, best_count = max(counts.items(), key=lambda x: x[1])
    if best_count >= 3:
        return best_phrase
    return ""


def _scene_part(prompt: str) -> str:
    """Return only the scene description, without shared guard/continuity rules or section prefix."""
    p = prompt or ""
    m = re.search(r"Editorial source section:\s*(.+?)\.\s", p)
    if m:
        return p[m.end():]
    for marker in _SCENE_MARKERS:
        idx = p.find(marker)
        if idx >= 0:
            return p[idx:]
    return p


def _with_loc(text: str, place_in: str) -> str:
    """Append location phrase only if a main location was actually detected."""
    if place_in:
        return f"{text} {place_in}.".replace("  ", " ")
    return f"{text}."


def _caption_from_section(section: str, place_in: str) -> str:
    s = (section or "").strip()
    if not s:
        return _with_loc("Практический кадр из поездки: детали, влияющие на комфорт и бюджет", place_in)
    if place_in:
        return f"Раздел «{s}»: иллюстрация к рекомендациям {place_in}."
    return f"Раздел «{s}»: практическая иллюстрация к рекомендациям."


def _caption_from_prompt(prompt: str, place_in: str, index: int) -> str:
    p = (prompt or "").strip()
    low = _scene_part(p).lower()

    if "vaccin" in low or "привив" in low or "certificate" in low or "сертификат" in low:
        return _with_loc("Документы и сертификаты о прививках: что проверить перед поездкой", place_in)
    if "passport" in low or "паспорт" in low:
        return _with_loc("Паспорт и документы: что подготовить до выезда", place_in)
    if "bank card" in low or "bank cards" in low or "cash" in low or "наличн" in low:
        return _with_loc("Финансовый резерв: банковские карты и наличные на случай блокировки", place_in)
    if "insurance" in low or "страхов" in low or "policy" in low or "полис" in low:
        return _with_loc("Медицинская страховка: что проверить в полисе до выезда", place_in)
    if "pharmacy" in low or "first-aid" in low or "first aid" in low or "аптечк" in low or "лекарств" in low:
        return _with_loc("Аптечка и лекарства: что взять с собой в поездку", place_in)
    if "weather" in low or "forecast" in low or "прогноз" in low:
        return _with_loc("Проверка прогноза погоды: как спланировать поездку заранее", place_in)
    if "smartphone" in low or "laptop" in low or "phone" in low or "смартфон" in low or "ноутбук" in low:
        return _with_loc("Проверка билетов и прогноза через смартфон: что уточнить до выезда", place_in)
    if "safety sign" in low or "warning" in low or "rules" in low or "правила" in low or "знаки" in low or "безопасн" in low:
        return _with_loc("Безопасность на месте: правила, знаки и меры предосторожности", place_in)
    if "suitcase" in low or "luggage" in low or "багаж" in low or "чемодан" in low:
        return _with_loc("Сборы в поездку: багаж, документы и чек-лист перед выездом", place_in)
    if "elephant" in low or "слон" in low:
        return _with_loc("Слон рядом с курортной зоной: как соблюдать правила безопасности", place_in)
    if "monkey" in low or "обезьян" in low:
        return _with_loc("Обезьяны рядом с курортом: почему важно не кормить животных", place_in)
    if "crocodile" in low or "крокодил" in low:
        return _with_loc("Водоём и дикая фауна: что проверить перед прогулкой у воды", place_in)
    if "beach" in low or "пляж" in low or "sandy" in low:
        return _with_loc("Пляжная зона: как выбрать безопасный и удобный участок для отдыха", place_in)
    if "temple" in low or "храм" in low or "buddhist" in low:
        return _with_loc("Храмовая архитектура: детали маршрута и правила посещения", place_in)
    if "tuk-tuk" in low or "street market" in low or "market" in low or "street" in low or "рынок" in low or "улиц" in low:
        return _with_loc("Городская среда и транспорт: местный колорит и способы передвижения", place_in)
    if "longtail" in low or "boat" in low or "лодк" in low or "катер" in low:
        return _with_loc("Водный транспорт и побережье: как планировать прогулки и переезды", place_in)
    if "buffet" in low or "food table" in low or "terrace" in low or "фуршет" in low or "террас" in low:
        return _with_loc("Открытая терраса и питание: как избежать лишних расходов", place_in)
    if "hotel" in low or "resort" in low or "accommodation" in low or "отель" in low or "жиль" in low:
        return _with_loc("Размещение: на что смотреть при выборе отеля", place_in)
    if "nature" in low or "landscape" in low or "forest" in low or "mountain" in low or "природ" in low:
        return _with_loc("Природа и сезонные особенности: что учитывать при планировании прогулок", place_in)
    if "scenic" in low or "hero" in low or "общий вид" in low:
        return _with_loc("Общий вид и атмосфера места: детали, которые помогают представить поездку", place_in)

    defaults = [
        "Подготовка к поездке: документы, билеты и чек-лист перед выездом",
        "Практический кадр из поездки: детали, которые влияют на комфорт и бюджет",
        "Поездка без лишних расходов: типичные ошибки и как их избежать",
        "Сезонные особенности поездки: что учесть заранее",
        "Безопасность и комфорт в путешествии: итоговый взгляд",
    ]
    return _with_loc(defaults[(index - 1) % len(defaults)], place_in)


def _extract_section_from_prompt(prompt: str) -> str:
    m = re.search(r"Editorial source section:\s*(.+?)\.\s", prompt or "")
    return m.group(1).strip() if m else ""


def _captions(headline: str, image_count: int, *, article_markdown: str = "", candidates: list[dict] | None = None) -> list[str]:
    """Captions tied to each image's actual scene first, then section, then neutral fallback."""
    candidates = list(candidates or [])
    combined = f"{headline}\n{article_markdown}"
    place_in = _detect_place_in(combined, headline)

    prompts = []
    sections = []
    for idx in range(image_count):
        item = candidates[idx] if idx < len(candidates) and isinstance(candidates[idx], dict) else {}
        prompts.append(str(item.get("prompt") or item.get("image_prompt") or "").strip())
        section = str(item.get("section_heading") or item.get("heading") or "").strip()
        if not section:
            section = _extract_section_from_prompt(str(item.get("prompt") or ""))
        sections.append(section)

    unique_prompts = {p.lower() for p in prompts if p}
    use_prompts = len(unique_prompts) > 1

    captions: list[str] = []
    for idx in range(image_count):
        item = candidates[idx] if idx < len(candidates) and isinstance(candidates[idx], dict) else {}
        explicit_caption = str(item.get("caption") or "").strip()
        if explicit_caption:
            captions.append(explicit_caption[:220])
            continue

        # Приоритет — сцена из уникального промпта
        if use_prompts and prompts[idx]:
            captions.append(_caption_from_prompt(prompts[idx], place_in, idx + 1))
            continue

        # Если промптов нет или они одинаковые — раздел статьи
        if sections[idx]:
            captions.append(_caption_from_section(sections[idx], place_in))
            continue

        # Финальный fallback — нейтральная подпись по индексу
        captions.append(_caption_from_prompt("", place_in, idx + 1))

    return captions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--article-id', type=int, required=True)
    parser.add_argument('--batch-id', type=int, required=True)
    parser.add_argument('--source-root', default='source-artifact')
    parser.add_argument('--send-article-zip', action='store_true')
    args = parser.parse_args()

    batch_result = query(
        'SELECT id,article_id,status,candidate_json FROM image_batches WHERE id=?',
        [args.batch_id],
    ) or {}
    batches = batch_result.get('results', [])
    if not batches:
        raise SystemExit(f'Image batch #{args.batch_id} not found')
    batch = batches[0]
    if int(batch.get('article_id')) != args.article_id:
        raise SystemExit('Image batch/article mismatch')
    if batch.get('status') != 'approved':
        raise SystemExit(f"Image batch is not approved: {batch.get('status')}")

    article_result = query(
        'SELECT id,headline,article_markdown,created_at FROM articles WHERE id=? AND quality_ok=1',
        [args.article_id],
    ) or {}
    articles = article_result.get('results', [])
    if not articles:
        raise SystemExit(f'Quality-approved article #{args.article_id} not found')
    article = articles[0]
    headline = str(article.get('headline') or '')
    article_markdown = str(article.get('article_markdown') or '')

    batch_folder = _find_batch_folder(Path(args.source_root), args.batch_id)
    candidates = json.loads(batch.get('candidate_json') or '[]')
    if len(candidates) < MIN_APPROVED_IMAGES or len(candidates) > MAX_APPROVED_IMAGES:
        raise SystemExit(
            f'Approved batch must contain {MIN_APPROVED_IMAGES}-{MAX_APPROVED_IMAGES} candidates; got {len(candidates)}'
        )
    images = [batch_folder / str(item['file']) for item in candidates]
    if any(not p.is_file() for p in images):
        raise SystemExit('One or more approved image files are missing from source artifact')

    image_count = len(images)
    captions = _captions(
        headline,
        image_count,
        article_markdown=article_markdown,
        candidates=candidates,
    )
    folder, docx_path, zip_path = build_article_package(
        article_id=args.article_id,
        headline=headline,
        article_markdown=article_markdown,
        approved_images=images,
        output_root='data/packages',
        captions=captions,
    )

    now = datetime.now(timezone.utc)
    package_day = _article_day(str(article.get('created_at') or ''))
    run_id = os.getenv('GITHUB_RUN_ID', '').strip()
    artifact_name = f'article-package-{args.article_id}-{args.batch_id}'
    query(
        """
        INSERT INTO article_packages(
            article_id,batch_id,package_day,source_run_id,artifact_name,status,created_at,updated_at
        ) VALUES(?,?,?,?,?,'ready',?,?)
        ON CONFLICT(article_id) DO UPDATE SET
            batch_id=excluded.batch_id,
            package_day=excluded.package_day,
            source_run_id=excluded.source_run_id,
            artifact_name=excluded.artifact_name,
            status='ready',
            updated_at=excluded.updated_at
        """,
        [args.article_id, args.batch_id, package_day, run_id, artifact_name, now.isoformat(), now.isoformat()],
    )

    telegram_message_id = None
    if args.send_article_zip:
        telegram_message_id = send_document(
            zip_path,
            caption=(
                f'📦 Готовый пример статьи #{args.article_id}\n'
                f'{headline}\n'
                f'Word с {image_count} изображениями по тексту + {image_count} JPG в ZIP.'
            ),
        )
        print(f'ARTICLE_SAMPLE_SENT message_id={telegram_message_id}')

    pointer = {
        'article_id': args.article_id,
        'batch_id': args.batch_id,
        'package_day': package_day,
        'image_count': image_count,
        'captions': captions,
        'folder': str(folder),
        'docx': str(docx_path),
        'zip': str(zip_path),
        'artifact_name': artifact_name,
        'telegram_message_id': telegram_message_id,
    }
    Path('data/current_package.json').write_text(json.dumps(pointer, ensure_ascii=False, indent=2), encoding='utf-8')
    print('ARTICLE_PACKAGE_READY', json.dumps(pointer, ensure_ascii=False))


if __name__ == '__main__':
    main()