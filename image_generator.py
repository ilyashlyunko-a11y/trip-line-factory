from __future__ import annotations

import base64
import datetime
import io
import json
import logging
import os
import re
import textwrap
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

from image_quota import FLUX_SCHNELL_NEURONS_PER_IMAGE, reserve_neurons

OUT = Path('data/images')
OUT.mkdir(parents=True, exist_ok=True)
CLOUDRU_IMAGE_MODEL = os.getenv('CLOUDRU_IMAGE_MODEL', 'google/gemini-3.1-flash-lite-image').strip()
CLOUDRU_BASE_URL = os.getenv('CLOUDRU_BASE_URL', 'https://foundation-models.api.cloud.ru/v1').strip().rstrip('/')

log = logging.getLogger(__name__)


def make_cover(title, category='Путешествия'):
    """Legacy local cover kept for backward compatibility/fallback metadata."""
    safe = re.sub(r'[^\w\-а-яА-Я ]+', '', title)[:60].strip().replace(' ', '_') or 'article'
    path = OUT / (datetime.datetime.now().strftime('%Y%m%d_%H%M%S_') + safe + '.jpg')
    img = Image.new('RGB', (1600, 900), '#171a1f')
    d = ImageDraw.Draw(img)
    for x in range(0, 1600, 40):
        d.rectangle((x, 0, x + 20, 900), fill=(24 + x // 20 % 20, 28 + x // 30 % 18, 35 + x // 40 % 20))
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 58)
        small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 30)
    except Exception:
        font = small = None
    d.text((90, 100), category.upper(), font=small, fill='white')
    lines = textwrap.wrap(title, width=34)
    y = 210
    for line in lines[:5]:
        d.text((90, y), line, font=font, fill='white')
        y += 72
    d.rounded_rectangle((90, 760, 430, 825), radius=18, fill=(230, 230, 230))
    d.text((120, 778), 'TRIP LINE', font=small, fill=(20, 20, 20))
    img.save(path, quality=90)
    return path


def _travel_mentions(text: str) -> list[str]:
    """Extract named destinations, countries, regions, hotels and resorts."""
    places = (
        "Сочи|Красная Поляна|Крым|Ялта|Севастополь|Анапа|Геленджик|Калининград|"
        "Санкт-Петербург|Москва|Казань|Алтай|Байкал|Карелия|Мурманск|Владивосток|"
        "Кавказ|Домбай|Приэльбрусье|Абхазия|Сухум|Пицунда|Гагра|"
        "Турция|Анталья|Стамбул|Бодрум|Египет|Хургада|Шарм-эш-Шейх|"
        "ОАЭ|Дубай|Абу-Даби|Таиланд|Пхукет|Паттайя|Бангкок|Самуи|"
        "Вьетнам|Нячанг|Муйне|Фантьет|Фукуок|Индонезия|Бали|Грузия|Тбилиси|Батуми|"
        "Армения|Ереван|Азербайджан|Баку|Казахстан|Алматы|Узбекистан|Ташкент|Самарканд|"
        "Китай|Хайнань|Япония|Токио|Киото|Южная Корея|Сеул|Шри-Ланка|Мальдивы|Сейшелы|"
        "Италия|Рим|Венеция|Флоренция|Милан|Испания|Барселона|Мадрид|Франция|Париж|"
        "Германия|Берлин|Мюнхен|Чехия|Прага|Австрия|Вена|Венгрия|Будапешт|"
        "Греция|Афины|Санторини|Кипр|Ларнака|Лимиссол|Черногория|Будва|Котор|"
        "Сербия|Белград|Хорватия|Дубровник|Португалия|Лиссабон|Нидерланды|Амстердам|"
        "Швейцария|Цюрих|Женева|Швеция|Стокгольм|Норвегия|Осло|Финляндия|Хельсинки|"
        "Исландия|Рейкьявик|Великобритания|Лондон|Ирландия|Дублин|"
        "США|Нью-Йорк|Майами|Лос-Анджелес|Сан-Франциско|Австралия|Сидней|"
        "Мексика|Канкун|Доминикана|Пунта-Кана|Куба|Гавана|Бразилия|Рио-де-Жанейро"
    )
    pattern = re.compile(
        rf"\b({places})(?:\s+[A-Za-zА-Яа-я0-9][A-Za-zА-Яа-я0-9-]*){{0,2}}",
        re.I,
    )
    stop = {
        "с", "и", "или", "против", "для", "при", "на", "в", "от", "до",
        "уже", "может", "был", "будет", "после", "перед", "что", "как", "где",
    }
    counts: dict[str, int] = {}
    canonical: dict[str, str] = {}
    for match in pattern.finditer(text or ""):
        place = match.group(1).strip()
        rest_parts = match.group(0).strip().split()[1:]
        while rest_parts and rest_parts[-1].lower() in stop:
            rest_parts.pop()
        subject = f"{place} {' '.join(rest_parts)}".strip(" ,.-")
        key = subject.lower()
        counts[key] = counts.get(key, 0) + 1
        canonical.setdefault(key, subject)
    return [
        canonical[key] for key in sorted(
            counts, key=lambda value: (-counts[value], (text or "").lower().find(value))
        )
    ]


# Обратная совместимость со старым именем
_vehicle_mentions = _travel_mentions


def _article_sections(article_markdown: str) -> list[dict]:
    """Return numbered article sections so every visual can cite its editorial source."""
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", article_markdown or "", re.M))
    sections = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(article_markdown or "")
        body = (article_markdown or "")[match.end():end].strip()
        sections.append({
            "index": index + 1,
            "heading": match.group(1).strip(),
            "body": body[:1800],
        })
    return sections


def _extract_json_object(text: str):
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I | re.S)
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None


def _yandex_visual_plan(
    headline: str,
    article_markdown: str,
    *,
    count: int,
    subject: str,
    comparison_subjects: list[str],
) -> list[dict] | None:
    """Ask one visual editor call to map images to actual article sections."""
    api_key = os.getenv("YANDEX_API_KEY", "").strip()
    folder_id = os.getenv("YANDEX_FOLDER_ID", "").strip()
    model = os.getenv("YANDEX_MODEL", "yandexgpt-5.1").strip() or "yandexgpt-5.1"
    if not api_key or not folder_id or "placeholder" in api_key.lower() or "placeholder" in folder_id.lower():
        return None

    sections = _article_sections(article_markdown)
    if not sections:
        return None
    comparison_rule = (
        f"The set compares {comparison_subjects[0]} and {comparison_subjects[1]}. "
        "Scene one must show both equally; include one individual scene for each; "
        "at least two scenes must clearly separate both travel options."
        if len(comparison_subjects) >= 2 else
        f"Every scene must depict the same destination, hotel or route: {subject}, keeping architecture, season and atmosphere consistent."
    )
    prompt = f"""You are the visual editor of a travel publication (Trip Line).
Create exactly {count} distinct English photo prompts for the supplied Russian article.

ARTICLE HEADLINE:
{headline}

FIXED VISUAL SUBJECT:
{subject}

ARTICLE SECTIONS:
{json.dumps(sections, ensure_ascii=False)}

RULES:
- Every scene must illustrate a concrete situation from one listed section, not a generic landscape.
- Use different section_index values whenever the article has enough sections.
- The action, location, season and travel scenario must agree with that section's text.
- {comparison_rule}
- Do not add another city, hotel, natural disaster, extreme weather or activity absent from the article.
- Photorealistic editorial travel photography, natural light, plausible environment where relevant.
- No readable text, logos, watermark, invented signs, collage, split screen or fantasy elements.
- Show architecture, interiors, landscapes, food, luggage or people when appropriate to the section.

Return only JSON:
{{"scenes":[{{"section_index":1,"prompt":"English visual description"}}]}}

ARTICLE:
{(article_markdown or "")[:14000]}"""
    try:
        response = requests.post(
            "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
            headers={"Authorization": f"Api-Key {api_key}", "Content-Type": "application/json"},
            json={
                "modelUri": f"gpt://{folder_id}/{model}",
                "completionOptions": {"stream": False, "temperature": 0.08, "maxTokens": 3500},
                "messages": [
                    {"role": "system", "text": "You are a strict travel visual editor (Trip Line). Return valid JSON only."},
                    {"role": "user", "text": prompt},
                ],
            },
            timeout=120,
        )
        response.raise_for_status()
        parsed = _extract_json_object(response.json()["result"]["alternatives"][0]["message"]["text"])
        scenes = parsed.get("scenes") if isinstance(parsed, dict) else None
        if not isinstance(scenes, list) or len(scenes) != count:
            raise ValueError("visual planner returned wrong scene count")

        valid = []
        section_ids = set()
        for item in scenes:
            if not isinstance(item, dict):
                raise ValueError("visual planner scene is not an object")
            section_index = int(item.get("section_index", 0))
            scene_prompt = str(item.get("prompt", "")).strip()
            if not (1 <= section_index <= len(sections)) or len(scene_prompt) < 80:
                raise ValueError("visual planner returned invalid section or short prompt")
            valid.append({
                "section_index": section_index,
                "section_heading": sections[section_index - 1]["heading"],
                "prompt": scene_prompt,
            })
            section_ids.add(section_index)
        if len(section_ids) < min(count, len(sections)):
            raise ValueError("visual planner repeated sections despite available article material")

        joined = "\n".join(item["prompt"].lower() for item in valid)
        if len(comparison_subjects) >= 2:
            first, second = comparison_subjects[:2]
            both = sum(first.lower() in item["prompt"].lower() and second.lower() in item["prompt"].lower() for item in valid)
            if first.lower() not in joined or second.lower() not in joined or both < min(2, count):
                raise ValueError("visual comparison plan does not balance both travel options")
        log.info("YANDEX_VISUAL_PLAN_OK scenes=%s sections=%s subject=%s", count, sorted(section_ids), subject)
        print(
            f"YANDEX_VISUAL_PLAN_OK scenes={count} "
            f"sections={','.join(str(x) for x in sorted(section_ids))} subject={subject}"
        )
        return valid
    except Exception as exc:
        log.warning("YANDEX_VISUAL_PLAN_FALLBACK reason=%s", exc)
        print(f"YANDEX_VISUAL_PLAN_FALLBACK reason={exc}")
        return None


def _render_visual_plan(
    plan: list[dict] | None,
    *,
    rules: str,
    subject: str,
    comparison_subjects: list[str],
) -> list[str] | None:
    if not plan:
        return None
    continuity = (
        f"Keep these two exact travel options visually consistent and distinct throughout the set: "
        f"{comparison_subjects[0]} and {comparison_subjects[1]}. "
        if len(comparison_subjects) >= 2 else
        f"Main subject in every frame: the exact same {subject}. Keep identical architecture, season, "
        "landscape character and atmosphere throughout the complete set. "
    )
    prompts = []
    for item in plan:
        scene = item["prompt"]
        if len(comparison_subjects) < 2 and subject.lower() not in scene.lower():
            scene = f"{subject}. {scene}"
        prompts.append(
            rules + continuity +
            f"Editorial source section: {item['section_heading']}. " + scene
        )
    return prompts


def editorial_prompts(
    headline: str,
    count: int = 5,
    *,
    article_markdown: str = "",
    category: str = "",
) -> list[str]:
    """Build five subject-aware travel editorial scenes without another AI call."""
    count = max(1, min(5, int(count)))
    context = f"{headline}\n{article_markdown}"
    subjects = _travel_mentions(context)
    comparison_words = re.search(
        r"\b(сравнен|сравнива|против|versus|\bvs\b|что выбрать|или)\b",
        context,
        re.I,
    )
    is_comparison = len(subjects) >= 2 and (
        bool(comparison_words) or str(category or "").strip().lower() in {"сравнения", "что выбрать"}
    )

    rules = (
        "Photorealistic editorial travel photography, realistic architecture, landscapes, hotel interiors, "
        "food and people when appropriate, natural daylight and seasonal weather, 16:9 composition. "
        "No readable text, signs, maps, logos, watermark, collage, split screen or fantasy elements. "
    )
    if is_comparison:
        first, second = subjects[:2]
        planned = _render_visual_plan(
            _yandex_visual_plan(
                headline,
                article_markdown,
                count=count,
                subject=f"{first} and {second}",
                comparison_subjects=[first, second],
            ),
            rules=rules,
            subject=f"{first} and {second}",
            comparison_subjects=[first, second],
        )
        if planned:
            return planned
        prompts = [
            rules + (
                f"Honest travel comparison cover: two clearly different destinations or hotels, "
                f"{first} on the left and {second} on the right, equal visual importance, realistic daylight, "
                "no split-screen UI or artificial text."
            ),
            rules + (
                f"Travel option one only: {first}, authentic exterior or landscape view, full scene visible, "
                f"natural light. No elements of {second} in this frame."
            ),
            rules + (
                f"Travel option two only: {second}, authentic exterior or landscape view, full scene visible, "
                f"natural light. No elements of {first} in this frame."
            ),
            rules + (
                f"Atmosphere comparison: representative street or resort scene in {first} and in {second}, "
                "clear seasonal and architectural difference, documentary style."
            ),
            rules + (
                f"Practical tourist planning scene comparing {first} and {second}: travel notes, luggage and "
                "two distinct environment views in natural daylight, editorial photojournalism."
            ),
        ]
        return prompts[:count]

    subject = subjects[0] if subjects else (headline or "the destination or hotel discussed in the article").strip()[:220]

    continuity = (
        f"Main travel subject in every frame: the exact same {subject}. Keep architecture, nature, "
        "season and atmosphere consistent throughout the complete set. "
    )
    planned = _render_visual_plan(
        _yandex_visual_plan(
            headline,
            article_markdown,
            count=count,
            subject=subject,
            comparison_subjects=[],
        ),
        rules=rules,
        subject=subject,
        comparison_subjects=[],
    )
    if planned:
        return planned

    scenes = [
        "Hero travel view: scenic exterior or landscape of the destination in soft natural daylight, editorial travel photography.",
        "Hotel or accommodation scene: exterior facade or welcoming lobby/terrace with realistic architecture and natural light.",
        "Local street, promenade or landmark view: authentic atmosphere, pedestrians and regional details without readable signs.",
        "Nature or seasonal landscape around the destination: plausible weather, calm documentary composition.",
        "Practical tourist scene: traveler with suitcase checking in or exploring the location, natural light, editorial photojournalism.",
    ]
    return [rules + continuity + scene for scene in scenes[:count]]


def generate_cloudflare_image(prompt: str, output_path: str | Path, *, quota_reserved: bool = False) -> dict:
    """Generate one 1024x1024 FLUX Schnell JPEG and return measured usage."""
    token = os.getenv('CLOUDFLARE_AI_API_TOKEN', '').strip()
    account = os.getenv('CLOUDFLARE_ACCOUNT_ID', '').strip()
    if not token or not account:
        raise RuntimeError('CLOUDFLARE_AI_API_TOKEN/CLOUDFLARE_ACCOUNT_ID не настроены')
    if not quota_reserved and not reserve_neurons(FLUX_SCHNELL_NEURONS_PER_IMAGE):
        raise RuntimeError('Workers AI daily factory neuron budget exhausted')

    url = f'https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{FLUX_MODEL}'
    response = requests.post(
        url,
        headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
        json={'prompt': prompt, 'steps': FLUX_STEPS},
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    image64 = (payload.get('result') or {}).get('image')
    if not image64:
        raise RuntimeError('Cloudflare Workers AI response has no result.image')
    raw = base64.b64decode(image64)
    image = Image.open(io.BytesIO(raw))
    image.load()
    if image.width <= 0 or image.height <= 0:
        raise RuntimeError('Generated image has invalid dimensions')

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image.save(path, format='JPEG', quality=92, optimize=True)

    usage = (payload.get('result') or {}).get('usage') or payload.get('usage') or {}
    measured = float(usage.get('neurons') or response.headers.get('cf-ai-neurons') or FLUX_SCHNELL_NEURONS_PER_IMAGE)
    return {
        'path': str(path),
        'resolution': [image.width, image.height],
        'neurons': measured,
        'model': FLUX_MODEL,
        'steps': FLUX_STEPS,
    }


def make_contact_sheet(images: list[str | Path], output_path: str | Path, headline: str = '') -> Path:
    """Create one Telegram preview image for an approved-size 3-5 candidate set."""
    count = len(images)
    if count < 3 or count > 5:
        raise ValueError(f'Contact sheet requires 3-5 images; got {count}')
    thumbs = []
    for src in images:
        im = Image.open(src).convert('RGB')
        thumbs.append(ImageOps.fit(im, (640, 640), method=Image.Resampling.LANCZOS))

    if count == 3:
        positions = [(0, 100), (640, 100), (1280, 100)]
        height = 780
    elif count == 4:
        positions = [(320, 100), (960, 100), (320, 760), (960, 760)]
        height = 1440
    else:
        positions = [(0, 100), (640, 100), (1280, 100), (320, 760), (960, 760)]
        height = 1440

    sheet = Image.new('RGB', (1920, height), 'white')
    draw = ImageDraw.Draw(sheet)
    try:
        title_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
        number_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 46)
    except Exception:
        title_font = number_font = None

    title = (headline or 'Набор изображений')[:100]
    draw.text((40, 25), title, fill='black', font=title_font)
    for idx, (im, pos) in enumerate(zip(thumbs, positions), 1):
        sheet.paste(im, pos)
        x, y = pos
        draw.ellipse((x + 18, y + 18, x + 86, y + 86), fill='white', outline='black', width=3)
        draw.text((x + 36, y + 24), str(idx), fill='black', font=number_font)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, 'JPEG', quality=88, optimize=True)
    return path


def _extract_image_bytes(payload: dict) -> bytes:
    """Достаём картинку из ответа Cloud.ru (OpenAI/Gemini-совместимый формат)."""
    def decode_candidate(value) -> bytes | None:
        if not value:
            return None
        if isinstance(value, dict):
            if value.get('b64_json'):
                return base64.b64decode(value['b64_json'])
            if isinstance(value.get('image_url'), dict) and value['image_url'].get('url'):
                return decode_candidate(value['image_url']['url'])
            if value.get('url'):
                return decode_candidate(value['url'])
            if value.get('data'):
                return decode_candidate(value['data'])
            return None
        if not isinstance(value, str):
            return None
        s = value.strip()
        m = re.search(r'data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)', s)
        if m:
            return base64.b64decode(re.sub(r'\s+', '', m.group(1)))
        if s.startswith(('http://', 'https://')):
            r = requests.get(s, timeout=120)
            r.raise_for_status()
            return r.content
        if len(s) > 256 and re.fullmatch(r'[A-Za-z0-9+/=\s]+', s):
            try:
                return base64.b64decode(re.sub(r'\s+', '', s))
            except Exception:
                return None
        return None

    for item in payload.get('data') or []:
        b = decode_candidate(item)
        if b:
            return b

    for choice in payload.get('choices') or []:
        msg = choice.get('message') or {}
        for img in msg.get('images') or []:
            b = decode_candidate(img)
            if b:
                return b
        content = msg.get('content')
        if isinstance(content, list):
            for part in content:
                b = decode_candidate(part)
                if b:
                    return b
        elif isinstance(content, str):
            b = decode_candidate(content)
            if b:
                return b

    raise RuntimeError(f"Cloud.ru image response has no image data: {str(payload)[:500]}")


def generate_cloudru_image(prompt: str, output_path: str | Path, *, quota_reserved: bool = False) -> dict:
    """Генерация одного изображения через Cloud.ru Foundation Models."""
    api_key = (os.getenv('OPENROUTER_API_KEY') or os.getenv('CLOUDRU_API_KEY') or '').strip()
    if not api_key:
        raise RuntimeError('OPENROUTER_API_KEY (Cloud.ru Key Secret) не настроен')

    base_url = os.getenv('CLOUDRU_BASE_URL', 'https://foundation-models.api.cloud.ru/v1').strip().rstrip('/')
    model = os.getenv('CLOUDRU_IMAGE_MODEL', 'google/gemini-3.1-flash-lite-image').strip()
    url = f"{base_url}/chat/completions"

    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    base_body = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.4,
    }

    response = None
    for extra in ({'modalities': ['image', 'text']}, {}):
        body = dict(base_body, **extra)
        response = requests.post(url, headers=headers, json=body, timeout=180)
        if response.status_code == 400 and 'modalities' in extra:
            log.warning('Cloud.ru rejected modalities, retrying without: %s', response.text[:300])
            continue
        break

    if not response.ok:
        raise RuntimeError(f"Cloud.ru image error {response.status_code}: {response.text[:500]}")

    payload = response.json()
    raw = _extract_image_bytes(payload)

    image = Image.open(io.BytesIO(raw))
    image.load()
    if image.width <= 0 or image.height <= 0:
        raise RuntimeError('Generated image has invalid dimensions')

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.mode != 'RGB':
        if 'A' in image.getbands():
            bg = Image.new('RGB', image.size, (255, 255, 255))
            bg.paste(image, mask=image.split()[-1])
            image = bg
        else:
            image = image.convert('RGB')
    image.save(path, format='JPEG', quality=92, optimize=True)

    usage = payload.get('usage') or {}
    return {
        'path': str(path),
        'resolution': [image.width, image.height],
        'neurons': 0.0,
        'model': model,
        'steps': 0,
        'usage': usage,
    }


# Перезаписываем старое имя, чтобы image_batch.py вызывал новый генератор Cloud.ru
generate_cloudflare_image = generate_cloudru_image