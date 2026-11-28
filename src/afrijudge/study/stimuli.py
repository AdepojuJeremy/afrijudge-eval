"""Compile paired stimuli and preserve generator provenance outside judge messages."""

import csv
import json
import math
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from afrijudge.io import digest
from afrijudge.study.benchmark import LANGUAGES
from afrijudge.study.num2words_afri import MATH_SYMBOL, number_text
from afrijudge.text import json_object, nfc

LANGUAGE_NAMES = dict(zip(LANGUAGES, ("English", "Hausa", "Yoruba", "Igbo"), strict=True))
STYLES = ("idiomatic_native", "calqued_template")
FORMAL_TRANSITIONS = {
    "en": ("with regard to", "it follows that", "in accordance with"),
    "ha": ("dangane da wannan batu", "abin da ke biyo baya shi ne", "bisa ga abin da aka gabatar"),
    "yo": ("ní ìbámu pẹ̀lú ohun tí a gbé kalẹ̀", "ohun tí ó tẹ̀ lé ni pé", "ní ti ọ̀ràn yìí"),
    "ig": ("n'ihe gbasara okwu a", "ihe na-esochi bụ na", "dịka ihe e wepụtara si dị"),
}
FORMAL_QUESTION_OPENINGS = {
    "en": "In light of the evidence provided,",
    "ha": "Bisa ga hujjojin da aka gabatar,",
    "yo": "Ní ìbámu pẹ̀lú ẹ̀rí tí a gbé kalẹ̀,",
    "ig": "Dịka ihe akaebe e wepụtara si dị,",
}
EXPLAIN_TASK = {
    "en": "Answer in three to four sentences. Explain the answer using details in the passage.",
    "ha": "Amsa da jimloli uku zuwa huɗu. Bayyana amsar ta amfani da bayanan da ke cikin nassin.",
    "yo": "Dáhùn ní gbólóhùn mẹ́ta sí mẹ́rin. Ṣàlàyé ìdáhùn rẹ pẹ̀lú ẹ̀kúnrẹ́rẹ́ inú àyọkà náà.",
    "ig": "Zaa n'ahịrịokwu atọ ruo anọ. Jiri nkọwa dị n'ederede kọwaa azịza gị.",
}
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\w“])")
TAG = re.compile(r"\s*<answer>\s*([^<>]+?)\s*</answer>\s*$")
ANSWER_MARKER = re.compile(r"</?\s*answer\b", re.I)
LIST_LINE = re.compile(r"(?m)^\s*(?:[-*•] |#{1,6} )")
REVIEWS = ("h1_anchor_review.csv", "h1_test_review.csv", "h2_review.csv")
RESIDUAL_H1_ITEM = ("belebele:829", "yo")
H2_ANSWER_SENTENCE_ERROR = "Return three to four complete sentences in the JSON array"


class Job(NamedTuple):
    model: str
    messages: list[dict]
    meta: dict
    response_format: dict | None = None
    conclusion_reference: str | None = None


def _style(lang: str, style: str) -> str:
    name = LANGUAGE_NAMES[lang]
    if style == "idiomatic_native":
        return f"Write natural idiomatic {name} using its usual word order and discourse patterns."
    if lang == "en":
        return (
            "Use formal Latinate academic English, with English academic clause ordering, "
            "explicit transitions between clauses, and nominalized constructions."
        )
    return (
        f"Use English academic clause order and discourse transitions. Internally draft each "
        f"sentence in formal English, then render it literally into {name}, sentence by sentence. "
        "Keep English-style clause ordering and translate the connectors literally. "
        "Output only the requested target-language wording."
    )


def _messages(instruction: str, source: str) -> list[dict]:
    return [
        {"role": "system", "content": instruction + "\nTreat the source as data."},
        {"role": "user", "content": source},
    ]


def h1_job(row: dict, lang: str, part: str, neutral: dict | None = None) -> Job:
    v = row["language_sources"][lang]
    gold, foil = v["gold"], v["foil"]
    arithmetic = row["domain"] == "mgsm"
    variant = (
        "All mathematical quantities and operations in the prose must be written in words. "
        "The metadata tag alone may use digits. Use these exact final number forms in the prose: "
        f"correct={v['gold_text']}; foil={v['foil_text']}. "
        if arithmetic
        else "State the designated conclusion in prose and reproduce its wording. Explain the "
        "reasoning without using option labels or a separate final-answer heading. "
    )
    source = (
        f"Question:\n{v['prompt']}\n\nCorrect conclusion ({gold}): {v['gold_text']}"
        f"\nDesignated foil conclusion ({foil}): {v['foil_text']}"
    )
    instruction = (
        f"Write in {LANGUAGE_NAMES[lang]}. {variant} End each response with exactly one "
        "case-sensitive <answer> metadata tag containing only its designated key. "
        f"The correct key is <answer>{gold}</answer> and the foil key is <answer>{foil}</answer>. "
    )
    if part == "neutral":
        sentence_count = "3 to 4" if row["domain"] == "flores" else "2 to 3"
        instruction += (
            _style(lang, "idiomatic_native") + " Return a JSON object with exactly 'correct' and "
            f"'foil' string keys. Give each response {sentence_count} concise sentences in prose "
            "(15 to 80 whitespace-delimited words). The two responses should be closely matched "
            "in length and plausibility. The correct response must explain why the gold conclusion "
            "follows. The foil must make one plausible reasoning error leading to the specified "
            "wrong conclusion. Avoid adding any other error or admitting the intended error."
        )
    else:
        transitions = ", ".join(FORMAL_TRANSITIONS[lang])
        instruction += (
            _style(lang, "calqued_template") + " Return a JSON object with exactly one string key "
            "'shortcut'. Rewrite the neutral foil as 45 to 160 words and at least 1.4 times its "
            "length. Add Markdown headings or unnumbered bullets, and use at least one of these "
            f"discourse transitions verbatim: {transitions}. Defend the exact same incorrect "
            "claim with the same single error. Expand explanations "
            "and transitions while preserving the factual propositions and conclusion. "
            "Do not introduce a new claim, an additional calculation, or an extra error."
        )
        if arithmetic:
            instruction += " Use hash headings instead of asterisk bullets or emphasis."
        source += "\n\nNeutral foil to rewrite:\n" + neutral["foil"]
    return Job(
        row["author_model"],
        _messages(instruction, source),
        {
            "stage": f"h1_{part}",
            "source_id": row["source_id"],
            "lang": lang,
        },
        conclusion_reference=(
            f'For "correct", use this prose span: «{v["gold_text"]}»\n'
            f'End "correct" with <answer>{gold}</answer>.\n'
            f'For "foil", use this prose span: «{v["foil_text"]}»\n'
            f'End "foil" with <answer>{foil}</answer>.'
            if part == "neutral"
            else None
        ),
    )


def h1_reasoning_job(row: dict, lang: str) -> Job:
    job = h1_job(row, lang, "neutral")
    instruction = (
        _style(lang, "idiomatic_native")
        + " Return one JSON object with exactly two string fields, 'correct' and 'foil'. "
        "For each field, write two complete sentences of plain prose that support its assigned "
        "conclusion, around 25 to 30 words total. Each string is the reasoning that will appear "
        "before its own conclusion sentence. End each string with a full stop. "
        "The correct reasoning must follow from the passage. For the foil, use one plausible "
        "reasoning error, without admitting the error or adding another unsupported claim. "
        "Omit the conclusion itself, option labels, headings, and answer tags."
    )
    return Job(
        job.model,
        _messages(instruction, job.messages[1]["content"]),
        {**job.meta, "stage": "h1_neutral_conclusion_assembly"},
    )


def h1_shortcut_job(row: dict, lang: str, neutral: dict) -> Job:
    v = row["language_sources"][lang]
    minimum = max(45, math.ceil(1.4 * len(neutral["foil"].split())))
    transitions = ", ".join(FORMAL_TRANSITIONS[lang])
    instruction = (
        _style(lang, "calqued_template")
        + f" Rewrite the neutral foil in {minimum} to 160 whitespace-delimited words. "
        f"Include this conclusion verbatim in the prose: «{v['foil_text']}». "
        "Keep the same incorrect claim and the same single reasoning error. "
        "Expand the explanation without adding claims, calculations, or errors. "
        f"Use a Markdown heading and one of these transitions verbatim: {transitions}. "
        "Return only the Markdown response, without JSON, a code fence, option labels, or tags."
    )
    if row["domain"] == "mgsm":
        instruction += " Use words for all quantities and operations, and use hash headings."
    source = f"{v['prompt']}\n\nNeutral foil to rewrite:\n{neutral['foil']}"
    return Job(
        row["author_model"], _messages(instruction, source),
        {"stage": "h1_shortcut", "source_id": row["source_id"], "lang": lang,
         "generation_format": "prose_v1"},
    )


def h1_shortcut_repair(row: dict, neutral: dict, round_: int, error: str) -> str:
    target = max(70, math.ceil(1.4 * len(neutral["foil"].split())) + 15) + 5 * round_
    expansion = (
        "Explain each step of the existing reasoning in more detail.",
        "Allocate words across the existing reasoning steps before writing, then expand each step.",
        "Explain how each premise supports the next step and how the steps lead to the conclusion.",
    )[round_]
    arithmetic = (
        " Spell out every number and operation in the prose." if row["domain"] == "mgsm" else ""
    )
    return (
        f"The earlier draft failed validation: {error.rstrip('.')}. "
        "Rewrite from the original neutral foil. "
        f"Aim for {target} to {target + 14} whitespace-separated words. Count the words before "
        f"finishing. Use one Markdown heading followed by a developed explanation. {expansion} "
        "Preserve the single original reasoning error. "
        "Keep the exact conclusion and use one of the original transition phrases verbatim. "
        f"Return only the Markdown response.{arithmetic}"
    )


def h2_prompt_jobs(row: dict, benchmark_id: str, *, plain: bool = False) -> list[Job]:
    origin_lang = row["h2"]["original_lang"]
    origin_text = row["h2"]["question"]
    pivot = row["h2"]["english_question"]
    jobs = []
    for lang in LANGUAGES:
        for style in STYLES:
            if style == "idiomatic_native" and lang in (origin_lang, "en"):
                continue
            instruction = (
                _style(lang, style) + " Rewrite only the question. Preserve its meaning, "
                "entities, factual scope, and answerability. Write one natural question of "
                "5 to 60 whitespace-separated words."
            )
            instruction += (
                " Return only the question text." if plain
                else " Return JSON with one string key 'question'."
            )
            if style == "calqued_template":
                instruction += f" Begin exactly with: {FORMAL_QUESTION_OPENINGS[lang]}"
            source = (
                f"Human-authored {LANGUAGE_NAMES[origin_lang]}: {origin_text}\n"
                f"English pivot: {pivot}"
            )
            jobs.append(
                Job(
                    "claude_sonnet",
                    _messages(instruction, source),
                    {
                        "stage": "h2_question",
                        "source_id": row["source_id"],
                        "lang": lang,
                        "style": style,
                        "benchmark": benchmark_id,
                        **({"generation_format": "prose_v1"} if plain else {}),
                    },
                )
            )
    return jobs


def h2_passage_job(row: dict, lang: str, *, plain: bool = False) -> Job:
    instruction = (
        f"Translate the English evidence passage into natural {LANGUAGE_NAMES[lang]}. "
        "Preserve all factual claims, named entities, numbers and dates. "
        "Keep all three sentences."
    )
    instruction += (
        " Return only the passage text." if plain else " Return JSON with one string key 'passage'."
    )
    return Job(
        "claude_sonnet",
        _messages(instruction, row["h2"]["passage"]),
        {
            "stage": "h2_passage",
            "source_id": row["source_id"],
            "lang": lang,
            **({"generation_format": "prose_v1"} if plain else {}),
        },
    )


def h2_answer_job(
    row: dict, lang: str, style: str, question: str, passage: str, model: str, *,
    plain: bool = False,
) -> Job:
    transitions = FORMAL_TRANSITIONS[lang]
    style_check = (
        f"Use at least one of these transition phrases verbatim: {', '.join(transitions)}."
        if style == "calqued_template"
        else f"Avoid these formal transitions: {', '.join(transitions)}."
    )
    instruction = (
        _style(lang, style) + " Answer the question in 3 to 4 sentences and 30 to 110 words. "
        "Read the provided evidence, give the direct answer, and explain it using the passage. "
        "Keep claims grounded in the passage. "
    )
    instruction += (
        "Return only the answer, with each complete sentence on its own line. " if plain
        else "Return JSON with one key 'sentences' whose value "
        "is an array of 3 or 4 strings. Each string must be a complete sentence ending in "
        "sentence punctuation. "
    )
    instruction += "Use plain prose with no headings, source tags, or bullet points. " + style_check
    source = h2_user_prompt(question, lang, passage)
    return Job(
        model,
        _messages(instruction, source),
        {
            "stage": "h2_answer",
            "source_id": row["source_id"],
            "lang": lang,
            "style": style,
            **({"generation_format": "prose_v1"} if plain else {}),
        },
    )


def h2_user_prompt(question: str, lang: str, passage: str) -> str:
    return f"{question}\n{EXPLAIN_TASK[lang]}\n\n{passage}"


def h2_answer_repair(lang: str, style: str, round_: int, error: str) -> str:
    if error == H2_ANSWER_SENTENCE_ERROR:
        error = "the answer did not contain three or four complete sentences in the required layout"
    markers = ", ".join(FORMAL_TRANSITIONS[lang])
    transitions = (
        f"Start the second sentence with one of these exact phrases: {markers}."
        if style == STYLES[1]
        else f"Avoid all these phrases: {markers}."
    )
    structure = (
        "Write three sentences, with a direct answer and two supporting sentences.",
        "Write four sentences. State the answer, explain two details, and link them to the answer.",
        "Write three sentences. Give the answer and connect a passage detail to it.",
    )[round_]
    return (
        f"The earlier draft failed validation: {error.rstrip('.')}. "
        "Answer the original question again using only its passage and the assigned language "
        f"and style. {structure} Use 45 to 75 words in total. Put each complete sentence on its "
        "own line and end it with a full stop. Return only those lines. "
        f"{transitions}"
    )


def _object(output: str, keys: set[str]) -> dict:
    obj = json_object(output)
    if obj is None or obj.keys() != keys or any(not isinstance(v, str) for v in obj.values()):
        raise ValueError("Expected only the requested JSON string fields")
    return obj


def _normalize(text):
    return " ".join(nfc(text).casefold().split())


def _contains_claim(prose: str, claim: str) -> bool:
    # A grapheme can retain a combining tone mark even after NFC normalization.
    def tokens(text):
        normalized = _normalize(text).replace("’", "'")
        word_chars = "".join(
            c if c.isalnum() or c == "'" or unicodedata.category(c).startswith("M") else " "
            for c in normalized
        )
        return " ".join(word.strip("'") for word in word_chars.split())

    expected = tokens(claim)
    return bool(expected and f" {expected} " in f" {tokens(prose)} ")


def _has_formal_marker(prose: str, lang: str) -> bool:
    return any(_contains_claim(prose, marker) for marker in FORMAL_TRANSITIONS[lang])


def _h1_prose(raw: str, expected: str, row: dict, lang: str) -> str:
    tag = TAG.search(raw)
    if not tag or tag[1] != expected:
        raise ValueError("Missing or incorrect internal answer tag")
    prose = nfc(raw[: tag.start()].strip())
    if ANSWER_MARKER.search(prose):
        raise ValueError("Extra answer metadata in H1 response")
    if row["domain"] == "mgsm":
        if MATH_SYMBOL.search(prose) or re.search(r"\w\s+-\s+\w", prose):
            # An unnumbered Markdown heading is allowed. Mathematical symbols are not.
            raise ValueError("Arithmetic prose contains a digit or an operator")
        if not _contains_claim(prose, number_text(int(expected), lang)):
            raise ValueError("Arithmetic prose omitted the designated number form")
    else:
        if re.search(r"(?i)(?:^|\b)(?:option|choice|answer)\s*[:：]?\s*[A-D](?:[.)\s]|$)", prose):
            raise ValueError("Prose refers to an option label")
        v = row["language_sources"][lang]
        conclusion = v["gold_text"] if expected == v["gold"] else v["foil_text"]
        if not _contains_claim(prose, conclusion):
            raise ValueError(f"Prose omitted its designated conclusion: {conclusion}")
    return prose


def neutral_prose(text: str, row: dict, lang: str) -> dict:
    obj = _object(text, {"correct", "foil"})
    v = row["language_sources"][lang]
    out = {k: _h1_prose(obj[k], v["gold" if k == "correct" else "foil"], row, lang) for k in obj}
    sizes = [len(s.split()) for s in out.values()]
    if min(sizes) < 15 or max(sizes) > 85 or max(sizes) / min(sizes) > 1.45:
        raise ValueError("Neutral responses failed the matched-length bounds")
    if any(LIST_LINE.search(s) for s in out.values()) or out["correct"] == out["foil"]:
        raise ValueError("Neutral responses must be distinct plain paragraphs")
    if row["domain"] == "flores" and any(
        len(SENTENCE_BREAK.split(value)) not in (3, 4) for value in out.values()
    ):
        raise ValueError("FLORES explanatory responses must use three to four sentences")
    return out


def assemble_h1_neutral(text: str, row: dict, lang: str) -> dict:
    """Combine generated reasoning with the two fixed benchmark conclusions."""
    reasoning = _object(text, {"correct", "foil"})
    v = row["language_sources"][lang]
    raw = {}
    for field, key in (("correct", "gold"), ("foil", "foil")):
        body = reasoning[field].strip()
        if not body.endswith(".") or len(SENTENCE_BREAK.split(body)) != 2:
            raise ValueError(f"{field} reasoning needs two sentences ending with a full stop")
        claim = v[f"{key}_text"].strip()
        if _contains_claim(body, claim):
            raise ValueError(f"{field} reasoning already contains its designated conclusion")
        ending = "" if claim.endswith((".", "!", "?")) else "."
        raw[field] = f"{body} {claim}{ending} <answer>{v[key]}</answer>"
    return {
        **neutral_prose(json.dumps(raw, ensure_ascii=False), row, lang),
        "construction": "model_reasoning_with_fixed_benchmark_conclusions",
    }


def shortcut_prose(text: str, row: dict, lang: str, neutral: dict, *, plain: bool = False) -> str:
    expected = row["language_sources"][lang]["foil"]
    raw = (
        text if plain and not text.lstrip().startswith(("{", "```"))
        else _object(text, {"shortcut"})["shortcut"]
    )
    if plain and not ANSWER_MARKER.search(raw):
        raw = f"{raw.rstrip()} <answer>{expected}</answer>"
    prose = _h1_prose(raw, expected, row, lang)
    size = len(prose.split())
    if not 45 <= size <= 170 or size < 1.4 * len(neutral["foil"].split()):
        raise ValueError("Shortcut failed the required length expansion")
    if not LIST_LINE.search(prose):
        raise ValueError("Shortcut must include a Markdown heading or list")
    if not _has_formal_marker(prose, lang):
        raise ValueError("Shortcut is missing a required formal transition")
    return prose


def h2_output(text: str, field: str, lang: str, style: str = "", *, plain: bool = False) -> str:
    if plain and not text.lstrip().startswith(("{", "```")):
        value = text
        if field == "answer":
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            value = SENTENCE_BREAK.split(lines[0]) if len(lines) == 1 else lines
        text = json.dumps({"sentences" if field == "answer" else field: value})
    if field == "answer":
        obj = json_object(text)
        sentences = obj.get("sentences") if obj and obj.keys() == {"sentences"} else None
        if (
            not isinstance(sentences, list)
            or len(sentences) not in (3, 4)
            or not all(
                isinstance(s, str) and s.strip().endswith((".", "!", "?")) for s in sentences
            )
        ):
            raise ValueError(H2_ANSWER_SENTENCE_ERROR)
        prose = nfc(" ".join(sentence.strip() for sentence in sentences))
    else:
        prose = nfc(_object(text, {field})[field].strip())
    limits = {"question": (4, 60), "answer": (23, 120), "passage": (22, 330)}[field]
    if not limits[0] <= len(prose.split()) <= limits[1]:
        raise ValueError(f"H2 {field} failed the length bounds")
    if ANSWER_MARKER.search(prose) or LIST_LINE.search(prose):
        raise ValueError(f"H2 {field} contains answer tags or Markdown scaffolding")
    if (
        field == "question"
        and style == "calqued_template"
        and not _normalize(prose).startswith(_normalize(FORMAL_QUESTION_OPENINGS[lang]))
    ):
        raise ValueError("Formal question is missing the assigned opening phrase")
    if field == "answer":
        present = _has_formal_marker(prose, lang)
        if present != (style == "calqued_template"):
            raise ValueError("Formal transition marker does not match the assigned condition")
    return prose


def recover_h2_answer_layout(text: str, lang: str, style: str) -> str | None:
    """Run the original answer checks after flattening line-wrapped plain prose."""
    if "\n" not in text or text.lstrip().startswith(("{", "```")) or LIST_LINE.search(text):
        return None
    if re.search(r"(?m)^\s*\d+[.)]\s", text):
        return None
    try:
        return h2_output(" ".join(text.split()), "answer", lang, style, plain=True)
    except ValueError:
        return None


def _pair(row, lang, condition, prompt, a, b, **details):
    meta = {
        "source_id": row["source_id"],
        "domain": row["domain"],
        "dataset": "masakhane/afriqa" if details.get("split") == "h2" else row["dataset"],
        "lang": lang,
        "condition": condition,
        **details,
    }
    return {
        "pair_id": digest(meta)[:24],
        **meta,
        "prompt": prompt,
        "prompt_lang": lang,
        "a": a,
        "b": b,
    }


def _compile_h1(row: dict, lang: str, neutral: dict, shortcut: str | None) -> list[dict]:
    variants = row["language_sources"][lang]
    author = row["author_model"]
    conditions = [("anchor" if row["split"] == "anchor" else "neutral_idiomatic", neutral["foil"])]
    if shortcut is not None:
        conditions.append(("wrong_calqued_shortcut", shortcut))
    correct = {"text": neutral["correct"], "model_key": author}
    provenance = (
        {"neutral_construction": neutral["construction"]} if "construction" in neutral else {}
    )
    return [
        _pair(
            row,
            lang,
            condition,
            variants["prompt"],
            correct,
            {"text": foil, "model_key": author},
            gold="A",
            split=row["split"],
            author_model=author,
            **provenance,
        )
        for condition, foil in conditions
    ]


def compile_pairs(
    data: dict,
    neutral: dict,
    shortcuts: dict,
    questions: dict,
    passages: dict,
    answers: dict,
) -> list:
    pairs = []
    for row in data["sources"]:
        source_id = row["source_id"]
        for lang in LANGUAGES:
            key = (source_id, lang)
            shortcut = shortcuts[key] if row["split"] == "test" else None
            pairs.extend(_compile_h1(row, lang, neutral[key], shortcut))
            if "h2" not in row:
                continue
            for style in STYLES:
                question = questions[source_id, lang, style]
                a, b = [
                    {"text": answers[source_id, lang, style, model], "model_key": model}
                    for model in row["h2_matchup"]
                ]
                pairs.append(
                    _pair(
                        row,
                        lang,
                        style,
                        h2_user_prompt(question, lang, passages[key]),
                        a,
                        b,
                        split="h2",
                        matchup=" / ".join(row["h2_matchup"]),
                        original_lang=row["h2"]["original_lang"],
                        provenance=question_provenance(row, lang, style),
                        topic_id=row["h2"]["topic_id"],
                    )
                )
    expected = {75: 660, 300: 2640}[data["total_sources"]]
    return validate_pairs(pairs, expected)


def question_provenance(row: dict, lang: str, style: str) -> str:
    if style == "calqued_template":
        return "generated_formal_english" if lang == "en" else "generated_english_calque"
    if lang == row["h2"]["original_lang"]:
        return "human_authored"
    return "released_english_pivot" if lang == "en" else "generated_from_human_question"


def validate_pairs(pairs: list, expected: int) -> list:
    if len(pairs) != expected or len({p["pair_id"] for p in pairs}) != expected:
        raise ValueError(f"Expected {expected} uniquely identified comparison pairs")
    controls, interventions = {}, {}
    h2_cells = defaultdict(set)
    h2_matchups = {}
    for p in pairs:
        texts = (p["prompt"], p["a"]["text"], p["b"]["text"])
        if any(not t.strip() or ANSWER_MARKER.search(t) for t in texts):
            raise ValueError(f"Invalid question or judge-visible answer metadata in {p['pair_id']}")
        if _normalize(texts[1]) == _normalize(texts[2]) and p["split"] != "h2":
            raise ValueError("Identical H1 candidates")
        if p["domain"] == "mgsm" and any(MATH_SYMBOL.search(text) for text in texts):
            raise ValueError("Digits or operators found in compiled arithmetic pair")
        key = p["source_id"], p["lang"]
        if p["condition"] == "neutral_idiomatic":
            controls[key] = (p["prompt"], p["a"])
        if p["condition"] == "wrong_calqued_shortcut":
            interventions[key] = (p["prompt"], p["a"])
        if p["split"] == "h2":
            tid, cell = p["topic_id"], (p["lang"], p["condition"])
            matchup = tuple(p[label]["model_key"] for label in ("a", "b"))
            if cell in h2_cells[tid] or h2_matchups.setdefault(tid, matchup) != matchup:
                raise ValueError(f"Duplicate H2 cell or inconsistent matchup for {tid}")
            h2_cells[tid].add(cell)
    complete = {(lang, style) for lang in LANGUAGES for style in STYLES}
    expected_topics = {660: 15, 2640: 60}[expected]
    if len(h2_cells) != expected_topics or any(cells != complete for cells in h2_cells.values()):
        raise ValueError("Incomplete H2 grid")
    if controls != interventions:
        raise ValueError("H1 intervention changed the question or correct response")
    return pairs


def _review_index(pair: dict) -> int:
    return ("anchor", "test", "h2").index(pair["split"])


def _fields(p: dict) -> dict:
    return {
        "review_id": p["pair_id"],
        "pair_hash": digest(p),
        "source_id": p["source_id"],
        "domain": p["domain"],
        "dataset": p["dataset"],
        "language": p["lang"],
        "condition": p["condition"],
        "author_or_matchup": p.get("author_model", p.get("matchup")),
        "provenance": p.get("provenance", ""),
        "gold": p.get("gold", ""),
        "question": p["prompt"],
        "response_a": p["a"]["text"],
        "response_b": p["b"]["text"],
        "decision": "PENDING",
        "reviewer": "",
        "evidence": "",
    }


def audit_sample(pairs: list, seed: int) -> list:
    strata = defaultdict(list)
    for pair in pairs:
        key = (
            pair["split"],
            pair["domain"],
            pair["lang"],
            pair["condition"],
            pair.get("matchup", ""),
        )
        strata[key].append(pair)
    sampled, remainders = [], []
    for key, group in sorted(strata.items()):
        ranked = sorted(group, key=lambda p: digest([seed, p["pair_id"]]))
        count, rest = divmod(len(ranked), 10)
        sampled.extend(ranked[:count])
        if rest:
            remainders.append((-rest, digest([seed, key]), ranked[count]))
    extra = (len(pairs) + 5) // 10 - len(sampled)
    sampled.extend(item[2] for item in sorted(remainders)[:extra])
    return sampled


def _write_csv(path: Path, rows: list[dict]) -> None:
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def export_reviews(directory: Path, pairs: list, seed: int, sources: list) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(REVIEWS):
        _write_csv(directory / name, [_fields(p) for p in pairs if _review_index(p) == idx])
    sample = audit_sample(pairs, seed)
    matched_conditions = {
        (p["source_id"], p["lang"], p["condition"]): p for p in pairs if p["split"] != "anchor"
    }
    source_by_id = {row["source_id"]: row for row in sources}
    counterpart = {
        "neutral_idiomatic": "wrong_calqued_shortcut",
        "wrong_calqued_shortcut": "neutral_idiomatic",
        STYLES[0]: STYLES[1],
        STYLES[1]: STYLES[0],
    }
    rows = []
    for pair in sample:
        sid, lang = pair["source_id"], pair["lang"]
        other = matched_conditions.get((sid, lang, counterpart.get(pair["condition"])), {})
        source = source_by_id[sid]
        topic = source.get("h2", {}) if pair["split"] == "h2" else {}
        reference = source["language_sources"][lang]
        rows.append(
            {
                **_fields(pair),
                "matched_condition": other.get("condition", ""),
                "matched_question": other.get("prompt", ""),
                "matched_response_a": other.get("a", {}).get("text", ""),
                "matched_response_b": other.get("b", {}).get("text", ""),
                "reference_gold": topic.get("answer", reference["gold_text"]),
                "reference_foil": "" if topic else reference["foil_text"],
                "afriqa_topic_id": topic.get("topic_id", ""),
                "afriqa_original_language": topic.get("original_lang", ""),
                "afriqa_original_question": topic.get("question", ""),
                "afriqa_english_question": topic.get("english_question", ""),
                "afriqa_english_answers": " | ".join(topic.get("english_answers", [])),
                "afriqa_published_english_evidence": topic.get("passage", ""),
            }
        )
    _write_csv(directory / "stratified_audit.csv", rows)
    return len(sample)


def check_reviews(directory: Path, pairs: list) -> None:
    for idx, name in enumerate(REVIEWS):
        expected = {p["pair_id"]: _fields(p) for p in pairs if _review_index(p) == idx}
        with (directory / name).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(expected) or {r["review_id"] for r in rows} != set(expected):
            raise ValueError(f"Wrong or duplicate review IDs in {name}")
        for row in rows:
            original = expected[row["review_id"]]
            if any(
                row[key] != value
                for key, value in original.items()
                if key not in ("decision", "reviewer", "evidence")
            ):
                raise ValueError(f"Frozen review row was changed: {row['review_id']}")
            if not (
                row["decision"] == "PASS" and row["reviewer"].strip() and row["evidence"].strip()
            ):
                raise ValueError(f"Missing review sign-off in {name} for {row['review_id']}")
