from analytics import get_strategy

# Тревел-намерение: покупка/бронь/сравнение/экономия
COMMERCIAL = [
    'купить', 'покупк', 'цена', 'цены', 'стоимост', 'бюджет', 'дешев',
    'выгод', 'скидк', 'акци', 'брониров', 'бронь', 'билет', 'авиабилет',
    'отель', 'отел', 'гостиниц', 'курорт', 'тур', 'путёвк', 'путевк',
    'перелет', 'перелёт', 'страховк', 'сравнить', 'сравн', 'проверить',
    'переплат', 'эконом', 'расход', 'трат'
]

# Практические тревел-советы: маршрут, сезон, сборы, документы
PRACTICAL = [
    'как', 'чек-лист', 'чеклист', 'ошибк', 'совет', 'гид', 'маршрут',
    'выходн', 'отпуск', 'каникул', 'зимой', 'летом', 'осенью', 'весной',
    'сезон', 'погод', 'чемодан', 'багаж', 'трансфер', 'паспорт',
    'документ', 'виза', 'парковк', 'экскурс', 'достопримеч', 'пляж',
    'горнолыж', 'термальн', 'кемпинг', 'глэмпинг'
]

# Опасные новостные темы, где из RSS-аннотации нельзя проверить цифры и законы
RISKY = [
    'субсиди', 'льгот', 'закон', 'штраф', 'компенсац', 'возврат',
    'обязан', 'тариф', 'пошлин', 'запрет', 'ограничен', 'правила въезда',
    'подорожа', 'подешеве', 'цены на авиабилеты'
]


def rank(topics):
    strategy = get_strategy().get('categories', {})

    def key(t):
        text = (t['title'] + ' ' + t.get('summary', '')).lower()
        bonus = (
            sum(4 for w in COMMERCIAL if w in text)
            + sum(2 for w in PRACTICAL if w in text)
            - sum(18 for w in RISKY if w in text)
        )
        evergreen = 8 if t.get('source') == 'evergreen' else 0
        learned = 0
        # Previous winners influence future topic selection without extra AI calls.
        for cat, stats in strategy.items():
            if cat.lower() in text:
                learned += min(20, stats.get('avg_views', 0) / 1000) + min(10, stats.get('avg_engagement', 0) * 2)
        return t.get('score', 0) + bonus + evergreen + learned

    ranked = sorted(topics, key=key, reverse=True)

    # Keep category diversity in each batch.
    result = []
    cats = {}
    for t in ranked:
        cat = t.get('source') if t.get('source') == 'evergreen' else 'news'
        if len(result) < 3 or cats.get(cat, 0) < 2:
            result.append(t)
            cats[cat] = cats.get(cat, 0) + 1
    for t in ranked:
        if t not in result:
            result.append(t)
    return result