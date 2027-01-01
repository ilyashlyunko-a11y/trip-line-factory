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


_PLACE_CAPTIONS = {
    "таиланд": "Таиланд",
    "пхукет": "Пхукет",
    "паттайя": "Паттайя",
    "бангкок": "Бангкок",
    "самуи": "Самуи",
    "краби": "Краби",
    "вьетнам": "Вьетнам",
    "нячанг": "Нячанг",
    "муйне": "Муйне",
    "турция": "Турция",
    "анталья": "Анталья",
    "стамбул": "Стамбул",
    "египет": "Египет",
    "хургада": "Хургада",
    "оаэ": "ОАЭ",
    "дубай": "Дубай",
    "сочи": "Сочи",
    "красная поляна": "Красная Поляна",
    "крым": "Крым",
    "москва": "Москва",
    "санкт-петербург": "Санкт-Петербург",
    "казань": "Казань",
    "бали": "Бали",
    "индонезия": "Индонезия",
    "грузия": "Грузия",
    "тбилиси": "Тбилиси",
    "армения": "Армения",
    "ереван": "Ереван",
    "казахстан": "Казахстан",
    "алматы": "Алматы",
    "хорватия": "Хорватия",
    "дубровник": "Дубровник",
    "италия": "Италия",
    "испания": "Испания",
    "греция": "Греция",
    "кипр": "Кипр",
    "черногория": "Черногория",
    "швейцария": "Швейцария",
}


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


def _detect_place(text: str) -> str:
    low = (text or '').lower()
    for ru, display in _PLACE_CAPTIONS.items():
        if ru in low:
            return display
    return ""


def _caption_from_prompt(prompt: str, place: str, index: int) -> str:
    p = (prompt or "").lower()
    loc = place or "локация из материала"

    if "elephant" in p or "слон" in p:
        if "buffet" in p or "terrace" in p or "фуршет" in p or "террас" in p:
            return f"Слон у открытой террасы отеля в {loc}: наглядный пример близости дикой природы и курортной зоны."
        return f"Дикая природа рядом с курортом в {loc}: слон в естественной среде, которую важно учитывать при выборе жилья."
    if "monkey" in p or "обезьян" in p:
        return f"Обезьяны рядом с курортной зоной в {loc}: почему важно соблюдать правила поведения и не кормить животных."
    if "crocodile" in p or "крокодил" in p:
        return f"Водоём и дикая фауна в {loc}: что проверить перед прогулкой у воды."
    if "beach" in p or "пляж" in p:
        return f"Пляжная зона в {loc}: как выбрать безопасный и удобный участок для отдыха."
    if "hotel" in p or "resort" in p or "accommodation" in p or "отель" in p or "жиль" in p:
        return f"Размещение в {loc}: на что смотреть при выборе отеля и проверке правил проживания."
    if "temple" in p or "храм" in p:
        return f"Храмовая архитектура в {loc}: детали маршрута и правила посещения."
    if "market" in p or "street" in p or "tuk-tuk" in p or "рынок" in p or "улиц" in p:
        return f"Городская среда и транспорт в {loc}: местный колорит и практичные способы передвижения."
    if "boat" in p or "longtail" in p or "лодк" in p:
        return f"Водный транспорт и побережье в {loc}: как планировать прогулки и переезды."
    if "luggage" in p or "documents" in p or "traveler" in p or "турист" in p:
        return f"Подготовка к поездке в {loc}: документы, багаж и чек-лист перед выездом."
    if "buffet" in p or "food" in p or "террас" in p or "фуршет" in p:
        return f"Открытая терраса и питание в {loc}: как избежать лишних расходов и неприятных сюрпризов."

    if index == 1:
        return f"Общий вид {loc}: атмосфера и детали, которые помогают представить поездку."
    if index == 2:
        return f"Инфраструктура и окружение в {loc}: что важно проверить до бронирования."
    return f"Практический кадр из поездки в {loc}: детали, влияющие на комфорт и бюджет."


def _caption_from_section(section: str, place: str) -> str:
    s = (section or "").strip()
    loc = place or "локация из материала"
    if not s:
        return f"Практический кадр из поездки в {loc}: детали, влияющие на комфорт и бюджет."
    return f"Раздел «{s}»: иллюстрация к рекомендациям для поездки в {loc}."


def _captions(headline: str, image_count: int, *, article_markdown: str = "", candidates: list[dict] | None = None) -> list[str]:
    """Human-facing editorial captions tied to each image's actual context, not just the headline."""
    candidates = list(candidates or [])
    combined = f"{headline}\n{article_markdown}"
    place = _detect_place(combined)
    fallback_subject = _subject_label(headline)

    captions: list[str] = []
    for idx in range(image_count):
        item = candidates[idx] if idx < len(candidates) and isinstance(candidates[idx], dict) else {}
        section = str(item.get("section_heading") or item.get("heading") or "").strip()
        prompt = str(item.get("prompt") or item.get("image_prompt") or "").strip()
        explicit_caption = str(item.get("caption") or "").strip()

        if explicit_caption:
            captions.append(explicit_caption[:220])
            continue

        if prompt:
            captions.append(_caption_from_prompt(prompt, place, idx + 1))
            continue

        if section:
            captions.append(_caption_from_section(section, place))
            continue

        # Fallback: vary by index using place/subject, never repeating the whole headline
        loc = place or fallback_subject or "локация из материала"
        templates = [
            f"Общий вид и атмосфера {loc}: что помогает представить поездку в реальных условиях.",
            f"Окружение и инфраструктура {loc}: детали, на которые стоит обратить внимание при планировании.",
            f"Практический кадр из поездки в {loc}: сезонные особенности и комфорт путешественника.",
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