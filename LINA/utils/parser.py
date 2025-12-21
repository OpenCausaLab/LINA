import sys
import spacy

SPACY_MODEL = "en_core_web_trf"
_NLP_MODEL = None


def get_nlp_model():
    global _NLP_MODEL
    if _NLP_MODEL is None:
        try:
            _NLP_MODEL = spacy.load(SPACY_MODEL)
        except OSError:
            sys.exit(f"[Error] SpaCy model '{SPACY_MODEL}' not found.")
    return _NLP_MODEL


def get_relation_mask_span(prompt_text):
    nlp = get_nlp_model()
    doc = nlp(prompt_text)

    ignore_keywords = [
        "background", "lighting", "view", "resolution",
        "quality", "style", "studio", "4k", "8k"
    ]

    valid_noun_tokens = []
    for token in doc:
        if token.pos_ not in ["NOUN", "PROPN"]:
            continue

        text_lower = token.text.lower()
        if any(kw in text_lower for kw in ignore_keywords):
            continue

        valid_noun_tokens.append(token)

    if len(valid_noun_tokens) < 2:
        return None

    subj_anchor = valid_noun_tokens[0]
    obj_anchor = valid_noun_tokens[-1]

    if subj_anchor == obj_anchor:
        return None

    raw_span_start = subj_anchor.idx + len(subj_anchor.text)

    candidate_end_token = obj_anchor.left_edge
    if candidate_end_token.idx <= raw_span_start:
        raw_span_end = obj_anchor.idx
    else:
        raw_span_end = candidate_end_token.idx

    raw_text = prompt_text[raw_span_start:raw_span_end]
    stripped_text = raw_text.strip().strip(", ")

    if not stripped_text:
        return None

    final_start = prompt_text.find(stripped_text, raw_span_start)
    if final_start == -1:
        return None

    final_end = final_start + len(stripped_text)

    return (stripped_text, final_start, final_end)