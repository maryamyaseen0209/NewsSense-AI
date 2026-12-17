"""Story insights: three classic NLP techniques applied to one article.

1. Named entity recognition (NER): spaCy's pre-trained English model finds people, organisations,
   places, money amounts and so on. (If spaCy is not installed, a simple capital-letter rule is used.)
2. Keyword extraction with TF-IDF: the words/word pairs with the highest TF-IDF weight in this article,
   using the vocabulary and IDF values the SVM learned from the training set.
3. Extractive summarisation: score every sentence by the TF-IDF weight of its words, give the first
   sentence a small bonus (news puts the key fact first, "lead bias"), and keep the best 1-2 sentences.

None of these change the classification; they help a reader (or editor) see what the story is about.
"""
import math
import re
from collections import Counter, defaultdict

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# spaCy label -> group shown in the interface
ENTITY_GROUPS = {
    "PERSON": "People", "ORG": "Organisations", "GPE": "Places", "LOC": "Places", "FAC": "Places",
    "NORP": "Groups", "EVENT": "Events", "PRODUCT": "Products", "WORK_OF_ART": "Products", "LAW": "Events",
    "MONEY": "Figures", "PERCENT": "Figures", "QUANTITY": "Figures", "DATE": "Dates", "TIME": "Dates",
}
# Names of news agencies/websites that appear as source tags in AG News, e.g. "(Reuters)".
# They describe where a story came from, not what it is about, so they get their own group.
SOURCE_NAMES = {
    "reuters", "ap", "afp", "associated press", "agence france-presse", "canadian press", "cp", "pc world",
    "space.com", "ziff davis", "newsfactor", "techweb", "washington post", "washingtonpost.com", "forbes.com",
    "cbs marketwatch", "marketwatch", "thestreet.com", "sports network", "the sports network", "businessweek",
    "newscientist.com", "investor's business daily", "infoworld", "eweek", "computerworld", "macworld",
    "cnet news.com", "zdnet", "usatoday.com", "afx", "techtarget", "internetnews.com", "ars technica",
}

_nlp = None
_nlp_error = None


def get_nlp():
    """Loads spaCy's small English model once (about 12 MB, 7 ms per article)."""
    global _nlp, _nlp_error
    if _nlp is None and _nlp_error is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except Exception as e:      # not installed: fall back to a simple rule
            _nlp_error = str(e).splitlines()[0][:160]
    return _nlp


def ner_method():
    return "spaCy en_core_web_sm" if get_nlp() is not None else "capital-letter rule (install spaCy for real NER)"


def _clean_entity(text):
    text = re.sub(r"^(the|The)\s+", "", text.strip(" .,'\"()"))
    return re.sub(r"'s$", "", text)


def _rule_based_entities(text):
    """Fallback: runs of capitalised words, skipping the first word of each sentence."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        for m in re.finditer(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}))*", sent):
            if m.start() == 0 and " " not in m.group(0):
                continue
            out.append((m.group(0), "Names"))
    return out


def entities(text, doc=None):
    nlp = get_nlp()
    if nlp is None:
        raw = _rule_based_entities(text)
    else:
        doc = doc if doc is not None else nlp(text)
        raw = [(e.text, ENTITY_GROUPS[e.label_]) for e in doc.ents if e.label_ in ENTITY_GROUPS]
    seen, out = set(), []
    for t, group in raw:
        t = _clean_entity(t)
        if len(t) < 2:
            continue
        if t.lower() in SOURCE_NAMES:
            group = "News sources"
        key = (t.lower(), group)
        if key not in seen:
            seen.add(key)
            out.append({"text": t, "group": group})
    return out


def _analyzer_and_weights(text, vectorizer):
    if vectorizer is not None:
        row = vectorizer.transform([text])
        names = vectorizer.get_feature_names_out() if not hasattr(vectorizer, "_ns_names") else vectorizer._ns_names
        vectorizer._ns_names = names          # cache the (large) feature-name array
        weights = {names[i]: float(v) for i, v in zip(row.indices, row.data)}
        return vectorizer.build_analyzer(), weights
    # Fallback without a trained vectorizer: term frequency without stop words
    analyzer = lambda s: [w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 2]
    counts = Counter(analyzer(text))
    total = sum(counts.values()) or 1
    return analyzer, {w: c / total for w, c in counts.items()}


def keywords(text, vectorizer=None, k=8):
    """Top TF-IDF terms of this article. A single word is dropped if a chosen word pair already contains it."""
    _, weights = _analyzer_and_weights(text, vectorizer)
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    chosen = []
    for term, w in ranked:
        words = term.split()
        if any(w in ENGLISH_STOP_WORDS or w.isdigit() or len(w) < 2 for w in words):
            continue                                   # skip "reported from", "289", "the"
        if any(src in term for src in ("reuters", "afp", "ap ")) or term in SOURCE_NAMES:
            continue                                   # agency names are sources, not topics
        if any(term in c["term"].split() for c in chosen if " " in c["term"]):
            continue
        chosen = [c for c in chosen if not (" " in term and c["term"] in term.split())]
        chosen.append({"term": term, "weight": w})
        if len(chosen) == k:
            break
    top = max((c["weight"] for c in chosen), default=1.0) or 1.0
    for c in chosen:
        c["weight"] = round(c["weight"] / top, 3)      # 1.0 = strongest keyword
    return chosen


def split_sentences(text, doc=None):
    nlp = get_nlp()
    if nlp is not None:
        doc = doc if doc is not None else nlp(text)
        sents = [s.text.strip() for s in doc.sents]
    else:
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text)
    # drop datelines such as "LAHORE (Reuters) - " so the summary starts with the news itself
    sents = [re.sub(r"^[A-Z][A-Z .,'-]{1,40}\([^)]{1,30}\)\s*-+\s*", "", s) for s in sents]
    return [s for s in sents if len(s.split()) >= 3]


def summarize(text, vectorizer=None, doc=None, lead_bonus=1.2):
    """Extractive summary: the 1-2 highest-scoring sentences, in their original order.
    score(sentence) = (sum of the article's TF-IDF weights of the sentence's terms) / sqrt(number of terms)."""
    sents = split_sentences(text, doc)
    if len(sents) < 3:
        return {"sentences": [], "reason": f"Only {len(sents)} sentence{'s' if len(sents) != 1 else ''}: the text is already a summary."}
    analyzer, weights = _analyzer_and_weights(text, vectorizer)
    scored = []
    for i, s in enumerate(sents):
        terms = set(analyzer(s))
        score = sum(weights.get(t, 0.0) for t in terms) / math.sqrt(max(1, len(terms)))
        if i == 0:
            score *= lead_bonus
        scored.append((score, i))
    n = 1 if len(sents) <= 5 else 2
    keep = sorted(i for _, i in sorted(scored, reverse=True)[:n])
    return {"sentences": [sents[i] for i in keep], "picked": keep, "total_sentences": len(sents),
            "scores": [round(s, 4) for s, _ in sorted(scored, key=lambda x: x[1])], "reason": None}


def story_insights(text, vectorizer=None):
    nlp = get_nlp()
    doc = nlp(text) if nlp is not None else None
    return {"entities": entities(text, doc), "keywords": keywords(text, vectorizer),
            "summary": summarize(text, vectorizer, doc), "ner_method": ner_method(),
            "keyword_method": "TF-IDF weights from the trained SVM vocabulary" if vectorizer is not None else "word frequency"}


def trending_entities(texts, predicted, top=10):
    """Entities mentioned most often across a batch of stories, with the section they mostly appeared in.
    News-agency names are counted separately because they are sources, not news."""
    nlp = get_nlp()
    docs = nlp.pipe(texts, batch_size=64) if nlp is not None else [None] * len(texts)
    counts, sections, sources = Counter(), defaultdict(Counter), Counter()
    display = {}
    for text, doc, pred in zip(texts, docs, predicted):
        for e in entities(text, doc):
            if e["group"] in ("Figures", "Dates"):
                continue
            key = e["text"].lower()
            if e["group"] == "News sources":
                sources[e["text"]] += 1
                continue
            display.setdefault(key, (e["text"], e["group"]))
            counts[key] += 1
            sections[key][int(pred)] += 1
    items = [{"text": display[k][0], "group": display[k][1], "count": c, "section": sections[k].most_common(1)[0][0]}
             for k, c in counts.most_common(top)]
    return {"items": items, "sources_hidden": dict(sources.most_common(5)), "ner_method": ner_method()}
