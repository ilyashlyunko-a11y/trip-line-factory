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
    """Return only the scene description, without shared guard/continuity rules."""
    p = prompt or ""
    for marker in _SCENE_MARKERS:
        idx = p.find(marker)
        if idx >= 0:
            return p[idx:]
    return p


def _caption_from_section(section: str, place_in: str) -> str:
    s = (section or "").strip()
    loc = place_in or "в выбранной локации"
    if not s:
        return f"Практический кадр {loc}: детали, влияющие на комфорт и бюджет."
    return f"Раздел «{s}»: иллюстрация к рекомендациям {loc}."


def _caption_from_prompt(prompt: str, place_in: str, index: int) -> str:
    p = (prompt or "").strip()
    loc = place_in or "в выбранной локации"

    # 1) Если промпт привязан к разделу статьи — используем название раздела
    m = re.search(r"Editorial source section:\s*(.+?)\.\s", p)
    if m:
        return _caption_from_section(m.group(1).strip(), place_in)

    # 2) Иначе работаем только с "сценой", без общих правил
    low = _scene_part(p).lower()

    if "elephant" in low or "слон" in low:
        if "buffet" in low or "terrace" in low or "фуршет" in low or "террас" in low:
            return f"Слон у открытой террасы отеля {loc}: наглядный пример близости дикой природы и курортной зоны."
        return f"Дикая природа рядом с курортом {loc}: слон в естественной среде, которую важно учитывать при выборе жилья."
    if "monkey" in low or "обезьян" in low:
        return f"Обезьяны рядом с курортной зоной {loc}: почему важно соблюдать правила поведения и не кормить животных."
    if "crocodile" in low or "крокодил" in low:
        return f"Водоём и дикая фауна {loc}: что проверить перед прогулкой у воды."
    if "beach" in low or "пляж" in low or "sandy" in low:
        return f"Пляжная зона {loc}: как выбрать безопасный и удобный участок для отдыха."
    if "temple" in low or "храм" in low or "buddhist" in low:
        return f"Храмовая архитектура {loc}: детали маршрута и правила посещения."
    if "tuk-tuk" in low or "street market" in low or "market" in low or "street" in low or "рынок" in low or "улиц" in low:
        return f"Городская среда и транспорт {loc}: местный колорит и практичные способы передвижения."
    if "longtail" in low or "boat" in low or "лодк" in low or "катер" in low:
        return f"Водный транспорт и побережье {loc}: как планировать прогулки и переезды."
    if "buffet" in low or "food table" in low or "terrace" in low or "фуршет" in low or "террас" in low:
        return f"Открытая терраса и питание {loc}: как избежать лишних расходов и неприятных сюрпризов."
    if "luggage" in low or "documents" in low or "traveler" in low or "tourist" in low or "турист" in low:
        return f"Подготовка к поездке {loc}: документы, багаж и чек-лист перед выездом."
    if "hotel" in low or "resort" in low or "accommodation" in low or "отель" in low or "жиль" in low:
        return f"Размещение {loc}: на что смотреть при выборе отеля и проверке правил проживания."
    if "nature" in low or "landscape" in low or "forest" in low or "mountain" in low or "природ" in low:
        return f"Природа и сезонные особенности {loc}: что учитывать при планировании прогулок."
    if "scenic" in low or "hero" in low or "общий вид" in low:
        return f"Общий вид {loc}: атмосфера и детали, которые помогают представить поездку."

    if index == 1:
        return f"Общий вид {loc}: атмосфера и детали, которые помогают представить поездку."
    if index == 2:
        return f"Инфраструктура и окружение {loc}: что важно проверить до бронирования."
    if index == 3:
        return f"Практический кадр из поездки {loc}: сезонные особенности и комфорт путешественника."
    if index == 4:
        return f"Детали маршрута {loc}: на что обратить внимание при планировании."
    return f"Заключительный кадр {loc}: общий вид и атмосфера места."


def _extract_section_from_prompt(prompt: str) -> str:
    m = re.search(r"Editorial source section:\s*(.+?)\.\s", prompt or "")
    return m.group(1).strip() if m else ""


def _captions(headline: str, image_count: int, *, article_markdown: str = "", candidates: list[dict] | None = None) -> list[str]:
    """Captions tied to each image's actual section/scene, never repeating the whole headline."""
    candidates = list(candidates or [])
    combined = f"{headline}\n{article_markdown}"
    place_in = _detect_place_in(combined, headline)
    fallback_subject = _subject_label(headline)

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

        # Приоритет — раздел статьи, к которому привязана картинка
        if sections[idx]:
            captions.append(_caption_from_section(sections[idx], place_in))
            continue

        # Иначе — по уникальному промпту сцены
        if use_prompts and prompts[idx]:
            captions.append(_caption_from_prompt(prompts[idx], place_in, idx + 1))
            continue

        # Fallback (старый батч с одинаковыми/пустыми промптами): разнообразим по индексу
        loc = place_in or fallback_subject or "в выбранной локации"
        templates = [
            f"Общий вид {loc}: атмосфера и детали, которые помогают представить поездку в реальных условиях.",
            f"Окружение и инфраструктура {loc}: что важно проверить до бронирования.",
            f"Практический кадр {loc}: сезонные особенности и комфорт путешественника.",
            f"Детали маршрута {loc}: на что обратить внимание при планировании.",
            f"Заключительный кадр {loc}: общий вид и атмосфера места.",
        ]
        captions.append(templates[idx % len(templates)])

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