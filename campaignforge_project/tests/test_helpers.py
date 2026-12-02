from app import evaluate_text_rules, normalize_brand_rules, split_text


def test_split_text_returns_chunks_with_overlap():
    chunks = split_text("creative production " * 200, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert all(chunks)


def test_legacy_string_brand_rule_becomes_prohibited_rule():
    rules = normalize_brand_rules(["guaranteed results"])
    assert rules[0]["type"] == "prohibited"
    assert rules[0]["keywords"] == ["guaranteed results"]


def test_visual_rule_is_sent_to_human_review_not_falsely_passed():
    concepts = [{"title": "Studio campaign", "rationale": "", "visual_direction": "Soft studio light", "scenes": []}]
    rules = [{"id": "BR009", "type": "visual", "description": "Use approved brand palette", "keywords": [], "severity": "medium"}]
    result = evaluate_text_rules(concepts, rules)
    assert result[0]["status"] == "review"


def test_prohibited_phrase_is_flagged():
    concepts = [{"title": "Guaranteed results", "rationale": "", "visual_direction": "", "scenes": []}]
    rules = [{"id": "BR001", "type": "prohibited", "description": "Do not promise guaranteed results", "keywords": ["guaranteed results"], "severity": "high"}]
    result = evaluate_text_rules(concepts, rules)
    assert result[0]["status"] == "fail"
