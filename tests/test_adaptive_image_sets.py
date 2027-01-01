def test_adaptive_image_set_reserves_five_when_affordable(monkeypatch):
    import image_batch

    cost = image_batch.FLUX_SCHNELL_NEURONS_PER_IMAGE
    monkeypatch.setattr(image_batch, 'image_quota_status', lambda: {'remaining': cost * 5.2})
    reservations = []
    monkeypatch.setattr(image_batch, 'reserve_neurons', lambda amount: reservations.append(amount) or True)

    assert image_batch._reserve_adaptive_set() == 5
    assert reservations == [cost * 5]


def test_adaptive_image_set_uses_four_when_only_four_are_affordable(monkeypatch):
    import image_batch

    cost = image_batch.FLUX_SCHNELL_NEURONS_PER_IMAGE
    monkeypatch.setattr(image_batch, 'image_quota_status', lambda: {'remaining': cost * 4.99})
    reservations = []
    monkeypatch.setattr(image_batch, 'reserve_neurons', lambda amount: reservations.append(amount) or True)

    assert image_batch._reserve_adaptive_set() == 4
    assert reservations == [cost * 4]


def test_adaptive_image_set_refuses_when_three_are_not_affordable(monkeypatch):
    import image_batch

    cost = image_batch.FLUX_SCHNELL_NEURONS_PER_IMAGE
    monkeypatch.setattr(image_batch, 'image_quota_status', lambda: {'remaining': cost * 2.99})
    monkeypatch.setattr(image_batch, 'reserve_neurons', lambda amount: True)

    try:
        image_batch._reserve_adaptive_set()
    except RuntimeError as exc:
        assert 'минимального набора из 3 изображений' in str(exc)
    else:
        raise AssertionError('Expected RuntimeError when three images are not affordable')


def test_adaptive_image_set_retries_smaller_atomic_reservation(monkeypatch):
    import image_batch

    cost = image_batch.FLUX_SCHNELL_NEURONS_PER_IMAGE
    monkeypatch.setattr(image_batch, 'image_quota_status', lambda: {'remaining': cost * 5})
    reservations = []

    def reserve(amount):
        reservations.append(amount)
        return amount == cost * 4

    monkeypatch.setattr(image_batch, 'reserve_neurons', reserve)

    assert image_batch._reserve_adaptive_set() == 4
    assert reservations == [cost * 5, cost * 4]


def test_document_package_accepts_three_to_five_images():
    import document_packager

    assert document_packager.MIN_APPROVED_IMAGES == 3
    assert document_packager.MAX_APPROVED_IMAGES == 5


def test_comparison_prompts_balance_both_destinations(monkeypatch):
    import image_generator
    monkeypatch.setattr(image_generator, '_yandex_visual_plan', lambda *a, **kw: None)
    from image_generator import editorial_prompts

    prompts = editorial_prompts(
        'Таиланд или Вьетнам: что выбрать для зимнего отдыха',
        5,
        article_markdown=(
            '## Таиланд\nТаиланд рассматривается как первый вариант.\n\n'
            '## Вьетнам\nВьетнам рассматривается как второй вариант.\n\n'
            '## Сравнение\nСравниваем Таиланд и Вьетнам.'
        ),
        category='Сравнения',
    )

    assert len(prompts) == 5
    assert all('Thailand' in prompt or 'Vietnam' in prompt for prompt in prompts)
    assert sum('Thailand' in prompt and 'Vietnam' in prompt for prompt in prompts) >= 3
    assert 'Thailand' in prompts[1] and 'No elements of Vietnam' in prompts[1]
    assert 'Vietnam' in prompts[2] and 'No elements of Thailand' in prompts[2]
    assert any('comparison' in prompt.lower() for prompt in prompts)


def test_single_destination_prompts_do_not_invent_comparison(monkeypatch):
    import image_generator
    monkeypatch.setattr(image_generator, '_yandex_visual_plan', lambda *a, **kw: None)
    from image_generator import editorial_prompts

    prompts = editorial_prompts(
        'Таиланд: отель и что проверить перед бронированием',
        5,
        article_markdown='Практический разбор выбора отеля в Таиланде перед поездкой.',
        category='Где остановиться',
    )

    assert len(prompts) == 5
    assert all('Thailand' in prompt for prompt in prompts)
    assert not any('two clearly different destinations' in prompt for prompt in prompts)


def test_generic_travel_topic_uses_one_destination_in_different_situations(monkeypatch):
    import image_generator
    monkeypatch.setattr(image_generator, '_yandex_visual_plan', lambda *a, **kw: None)
    from image_generator import editorial_prompts

    prompts = editorial_prompts(
        'Таиланд: отель, пляж и экскурсии',
        5,
        article_markdown=(
            '## Отель\nВыбор отеля в Таиланде.\n\n'
            '## Пляж\nЛучшие пляжи.\n\n'
            '## Экскурсии\nПопулярные экскурсии.'
        ),
        category='Куда поехать',
    )

    assert len(prompts) == 5
    assert all('Thailand' in prompt for prompt in prompts)


def test_semantic_visual_plan_binds_each_prompt_to_article_section(monkeypatch):
    import image_generator

    plan = [
        {'section_index': 1, 'section_heading': 'Городские экскурсии', 'prompt': 'A documentary travel scene showing a bustling street in Bangkok with tuk-tuks, temples and local life in natural daylight.'},
        {'section_index': 2, 'section_heading': 'Пляжи', 'prompt': 'A realistic beach scene with tropical white sand, turquoise water and palm trees in Thailand, natural daylight.'},
        {'section_index': 3, 'section_heading': 'Природа', 'prompt': 'A scenic nature view showing tropical forest and limestone cliffs in southern Thailand, calm documentary composition.'},
    ]
    captured = {}

    def fake_plan(headline, article_markdown, **kwargs):
        captured['headline'] = headline
        captured['article'] = article_markdown
        captured.update(kwargs)
        return plan

    monkeypatch.setattr(image_generator, '_yandex_visual_plan', fake_plan)
    article = (
        '## Городские экскурсии\nБангкок и другие города Таиланд привлекают туристов.\n\n'
        '## Пляжи\nЛучшие пляжи.\n\n'
        '## Природа\nНациональные парки.'
    )
    prompts = image_generator.editorial_prompts(
        'Таиланд: город, пляжи и природа',
        3,
        article_markdown=article,
        category='Куда поехать',
    )

    assert captured['article'] == article
    assert captured['count'] == 3
    assert all('Thailand' in prompt for prompt in prompts)
    assert all('Editorial source section:' in prompt for prompt in prompts)
    assert 'Городские экскурсии' in prompts[0]
    assert 'Пляжи' in prompts[1]
    assert 'Природа' in prompts[2]
    assert len(set(prompts)) == 3