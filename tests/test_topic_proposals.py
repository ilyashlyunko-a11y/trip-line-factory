from propose_topics import build_diverse_choices
from generate_approved_topic import _decode_summary, _writer_summary


def _item(title, score=50, idx=0):
    return {
        'title': title,
        'link': f'https://example.com/{idx}',
        'source': 'test-rss',
        'summary': f'Фактическая выжимка для {title}',
        'score': score - idx,
        'trend_title': '',
        'trend_views': 0,
        'trend_channel': '',
    }


def _candidates():
    names = [
        'Пхукет, 2027 г.', 'Паттайя, 2027 г.', 'Нячанг, 2027 г.',
        'Анталья, 2027 г.', 'Дубай, 2027 г.', 'Бали, 2027 г.',
        'Сочи, 2027 г.', 'Красная Поляна, 2027 г.', 'Калининград, 2027 г.',
        'Казань, 2027 г.', 'Тбилиси, 2027 г.', 'Ереван, 2027 г.',
    ]
    return [_item(title, idx=i) for i, title in enumerate(names, 1)]


def test_choice_set_has_mandatory_editorial_diversity():
    choices = build_diverse_choices(_candidates(), history=[])
    assert len(choices) == 5
    assert [x['format'] for x in choices] == ['single', 'single', 'comparison', 'practical', 'market']
    assert 'Что выбрать:' in choices[2]['title']
    assert 'что проверить перед поездкой' in choices[3]['title']
    assert 'Пять интересных направлений' in choices[4]['title']


def test_derived_topics_preserve_multiple_source_evidence():
    comparison = build_diverse_choices(_candidates(), history=[])[2]
    brief, sources = _decode_summary(comparison['summary'])
    assert 'сравнение' in brief.lower()
    assert len(sources) == 3
    writer = _writer_summary(brief, sources)
    assert 'ФАКТИЧЕСКАЯ БАЗА' in writer
    assert 'https://example.com/3' in writer
    assert 'https://example.com/5' in writer