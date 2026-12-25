"""
General-purpose query decomposition module for the tender RAG system.

Decomposes multi-part questions into independent retrieval questions
using deterministic, lightweight rules. No LLM/API calls.
"""

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class QueryDecomposition:
    """Structured query decomposition result."""
    original_question: str
    subquestions: List[str]
    answer_type: str          # factual | list | comparison | yes_no | mixed
    is_multi_part: bool


# Document name pattern (for preservation)
DOC_PATTERN = r"Tendernotice_\d+\.pdf"

# Known multi-word terms that should NOT be split at "and"
SINGLE_CONCEPT_PHRASES = [
    r"terms\s+and\s+conditions",
    r"technical\s+and\s+financial",
    r"plant\s+and\s+machinery",
    r"profit\s+and\s+loss",
    r"date\s+and\s+time",
    r"cost\s+and\s+price",
    r"quality\s+and\s+quantity",
    r"supply\s+and\s+install",
    r"design\s+and\s+build",
    r"bid\s+and\s+performance",
    r"test\s+and\s+commission",
    r"health\s+and\s+safety",
    r"rules\s+and\s+regulations",
    r"terms\s+and\s+specifications",
    r"scope\s+and\s+schedule",
]

# Question starter patterns (singular/plural) - word boundary for start-of-question matching
WH_STARTERS_SINGULAR = [
    r"^what\s+is\b",
    r"^which\s+is\b",
    r"^when\s+is\b",
    r"^where\s+is\b",
    r"^how\s+much\b",
    r"^how\s+long\b",
    r"^how\s+many\b",
    r"^who\s+is\b",
    r"^what\s+forms?\b",
    r"^what\s+kind\b",
    r"^what\s+type\b",
]
WH_STARTERS_PLURAL = [
    r"^what\s+are\b",
    r"^which\s+are\b",
    r"^when\s+are\b",
    r"^where\s+are\b",
    r"^who\s+are\b",
]
ALL_WH_STARTERS = WH_STARTERS_SINGULAR + WH_STARTERS_PLURAL

# WH-starters WITHOUT word boundaries for mid-question detection
# These are more flexible - match partial phrases like "what forms of", "when must", etc.
WH_STARTERS_MID = [
    r"what\s+is",
    r"which\s+is",
    r"when\s+is",
    r"where\s+is",
    r"how\s+much",
    r"how\s+long",
    r"how\s+many",
    r"who\s+is",
    r"what\s+forms?",
    r"what\s+forms\s+of",
    r"what\s+kind",
    r"what\s+type",
    r"what\s+are",
    r"which\s+are",
    r"when\s+are",
    r"where\s+are",
    r"who\s+are",
    r"when\s+must",
    r"when\s+should",
    r"when\s+will",
    r"when\s+can",
    r"where\s+can",
    r"where\s+should",
    r"how\s+often",
    r"how\s+many",
    r"why\s+is",
    r"why\s+are",
    r"why\s+must",
    r"who\s+can",
]

# Yes/No starters (must be at START of question)
YES_NO_STARTERS = [
    r"^is\b",
    r"^are\b",
    r"^was\b",
    r"^were\b",
    r"^do\b",
    r"^does\b",
    r"^did\b",
    r"^can\b",
    r"^could\b",
    r"^should\b",
    r"^will\b",
    r"^would\b",
]
# Comparison keywords
COMPARISON_KEYWORDS = [
    r"compare\b",
    r"versus\b",
    r"\bvs\b",
    r"highest\b",
    r"lowest\b",
    r"maximum\b",
    r"minimum\b",
    r"largest\b",
    r"smallest\b",
    r"higher\b",
    r"lower\b",
    r"best\b",
    r"worst\b",
    r"greater\b",
    r"lesser\b",
]
# List keywords
LIST_KEYWORDS = [
    r"\blist\b",
    r"\benumerate\b",
    r"\ball\b",
    r"\bevery\b",
    r"\beach\b",
    r"\bprovide\b",
    r"\bgive\b",
    r"\bshow\b",
]


def _detect_answer_type(question: str) -> str:
    """Detect the primary answer type from question structure."""
    q_lower = question.lower().strip()

    # Comparison takes precedence
    for kw in COMPARISON_KEYWORDS:
        if re.search(kw, q_lower):
            return "comparison"

    # List/enumeration
    for kw in LIST_KEYWORDS:
        if re.search(kw, q_lower):
            return "list"

    # Yes/No questions - must start with auxiliary verb or explicit yes/no
    for starter in YES_NO_STARTERS:
        if re.match(starter, q_lower):
            return "yes_no"
    if re.search(r"\byes\s*or\s*no\b", q_lower):
        return "yes_no"

    # Default to factual
    return "factual"


def _extract_document_refs(question: str) -> List[str]:
    """Extract document references from question, preserving original case."""
    return re.findall(DOC_PATTERN, question, re.IGNORECASE)


def _is_single_concept(text: str) -> bool:
    """Check if text contains known single-concept phrases that should NOT be split."""
    text_lower = text.lower()
    for phrase in SINGLE_CONCEPT_PHRASES:
        if re.search(phrase, text_lower):
            return True
    return False


def _mask_single_concepts(text: str) -> tuple[str, dict]:
    """Mask single-concept phrases with placeholders to protect from splitting."""
    masked = text
    mapping = {}
    for i, phrase in enumerate(SINGLE_CONCEPT_PHRASES):
        matches = list(re.finditer(phrase, masked, re.IGNORECASE))
        for m in matches:
            placeholder = f"__SINGLE_CONCEPT_{i}_{m.start()}__"
            mapping[placeholder] = m.group(0)
            masked = masked[:m.start()] + placeholder + masked[m.end():]
    return masked, mapping


def _unmask_single_concepts(text: str, mapping: dict) -> str:
    """Restore masked single-concept phrases."""
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text


def _split_repeated_questions(question: str) -> List[str]:
    """
    Split questions with repeated WH-starters that are separated by connectors:
    "What is X and what is Y?" -> ["What is X?", "What is Y?"]
    "What is X and when is Y?" -> ["What is X?", "When is Y?"]
    "What is X and how much is Y?" -> ["What is X?", "How much is Y?"]
    "What certificates are required and when must they be submitted?"
      -> ["What certificates are required?", "When must they be submitted?"]
    Only splits when second WH-starter is clearly in a new clause
    (preceded by connector like "and", "or", ", and", etc.)
    """
    q = question.strip()

    # Find ALL WH-starter occurrences with their text (using MID starters for mid-question)
    positions = []
    for starter in WH_STARTERS_MID:
        for m in re.finditer(starter, q, re.IGNORECASE):
            positions.append((m.start(), m.end(), m.group(0)))

    if len(positions) < 2:
        return [q]

    positions.sort()

    # Filter: keep starters that are either at start of question
    # or PRECEDED by a connector (the connector comes before the starter)
    valid_positions = []
    for i, (start, end, starter_text) in enumerate(positions):
        if i == 0:
            # First starter is always valid
            valid_positions.append((start, end, starter_text))
        else:
            # Check if PRECEDED by connector (connector is between prev part and this starter)
            # Look at text between previous starter END and this starter START
            prev_end = positions[i - 1][1]
            between_text = q[prev_end:start].strip()
            if re.search(r"(^|,)\s*(and|or|also|as well as|along with)\s*$", between_text, re.IGNORECASE):
                valid_positions.append((start, end, starter_text))

    if len(valid_positions) < 2:
        return [q]

    parts = []

    # Extract each subquestion from starter START to connector (or end)
    for i, (start, end, starter_text) in enumerate(valid_positions):
        # Find end of this subquestion: either connector before next starter, or end of string
        if i + 1 < len(valid_positions):
            # Text between this starter and next starter
            next_start = valid_positions[i + 1][0]
            between_text = q[start:next_start].strip()
            # Find the connector (and, or, etc.) and split there
            # The subquestion ends at the connector
            connector_match = re.search(r"\s+(and|or|also|as well as|along with)\s+", between_text, re.IGNORECASE)
            if connector_match:
                part = between_text[:connector_match.start()].strip()
            else:
                # No connector found - use text up to next starter
                part = between_text
        else:
            part = q[start:].strip()

        # Clean up: remove trailing "and" if present
        part = re.sub(r"\s+and\s*$", "", part, flags=re.IGNORECASE).strip()

        # Ensure ends with ?
        if part and not part.endswith(("?", ".")):
            part += "?"
        if part:
            parts.append(part)

    return parts if len(parts) > 1 else [q]


def _split_comma_attributes(question: str) -> List[str]:
    """
    Split comma-separated attributes:
    "What is X, Y, and Z?" -> ["What is X?", "What is Y?", "What is Z?"]
    "What are X, Y, and Z?" -> ["What are X?", "What are Y?", "What are Z?"]
    "What is X and Y?" -> ["What is X?", "What is Y?"]
    """
    q = question.strip()

    # Find the question starter
    starter_match = None
    for starter in ALL_WH_STARTERS:
        m = re.match(starter, q, re.IGNORECASE)
        if m:
            starter_match = m
            break

    if not starter_match:
        return [q]

    starter_text = starter_match.group(0)
    rest = q[starter_match.end():].strip()

    # Mask single concepts
    masked_rest, mapping = _mask_single_concepts(rest)

    # Split by commas
    parts = re.split(r",\s*", masked_rest)

    # Further split any " and " within parts
    final_parts = []
    for part in parts:
        subparts = re.split(r"\s+and\s+", part, flags=re.IGNORECASE)
        for sp in subparts:
            sp = sp.strip()
            if sp:
                final_parts.append(sp)

    if len(final_parts) <= 1:
        return [q]

    # Build full questions
    result = []
    is_plural = re.match(r"what\s+are\b", starter_text, re.IGNORECASE) is not None
    for part in final_parts:
        part = _unmask_single_concepts(part, mapping).strip()
        if not part:
            continue
        # Remove leading "and" if any
        part = re.sub(r"^and\s+", "", part, flags=re.IGNORECASE).strip()
        if not part:
            continue
        if is_plural:
            full_q = f"What are {part}"
        else:
            full_q = f"What is {part}"
        if not full_q.endswith(("?", ".")):
            full_q += "?"
        result.append(full_q)

    return result if len(result) > 1 else [q]


def _split_multi_doc_comparison(question: str) -> List[str]:
    """
    Split multi-document comparison with multiple attributes:
    "Compare Tendernotice_3.pdf and Tendernotice_12.pdf for EMD amount and bid validity."
    ->
    "Compare the EMD amounts of Tendernotice_3.pdf and Tendernotice_12.pdf."
    "Compare the bid validity periods of Tendernotice_3.pdf and Tendernotice_12.pdf."

    Also handles:
    "Compare the EMD, bid validity, and completion period of Tendernotice_3.pdf and Tendernotice_12.pdf."
    """
    q = question.strip()

    # Check for compare pattern
    if not re.search(r"\bcompare\b", q, re.IGNORECASE):
        return [q]

    # Extract all document references
    doc_refs = _extract_document_refs(q)
    if len(doc_refs) < 2:
        return [q]

    # Find "for" clause or "of" clause
    attrs_clause = None

    # Try "for" clause first
    for_match = re.search(r"\bfor\s+(.+)$", q, re.IGNORECASE)
    if for_match:
        attrs_clause = for_match.group(1).strip()
    else:
        # Try "of" clause (as in "Compare the EMD, bid validity of doc1 and doc2")
        of_match = re.search(r"\bof\s+(.+)$", q, re.IGNORECASE)
        if of_match:
            attrs_clause = of_match.group(1).strip()

    if not attrs_clause:
        return [q]

    if attrs_clause.endswith("."):
        attrs_clause = attrs_clause[:-1]

    # Mask single concepts in attrs_clause
    masked_for, mapping = _mask_single_concepts(attrs_clause)

    # Split by commas and "and"
    attrs = re.split(r",\s*", masked_for)
    final_attrs = []
    for attr in attrs:
        subparts = re.split(r"\s+and\s+", attr, flags=re.IGNORECASE)
        for sp in subparts:
            sp = _unmask_single_concepts(sp.strip(), mapping)
            if sp:
                final_attrs.append(sp)

    if len(final_attrs) <= 1:
        return [q]

    # Build comparison questions
    result = []
    for attr in final_attrs:
        # Pluralize attribute if needed
        attr_plural = attr
        if not re.search(r"\b(amount|period|validity|price|cost|value|sum)\b", attr, re.IGNORECASE):
            # Try to make plural form
            if attr.endswith("y") and not attr.endswith("ey"):
                attr_plural = attr[:-1] + "ies"
            elif not attr.endswith("s"):
                attr_plural = attr + "s"

        full_q = f"Compare the {attr_plural} of " + " and ".join(doc_refs) + "."
        if not full_q.endswith("."):
            full_q += "."
        result.append(full_q)

    return result if len(result) > 1 else [q]


def _split_same_operation_multiple_attrs(question: str) -> List[str]:
    """
    Split questions like:
    "Which tender has the lowest quoted price and which has the highest EMD?"
    ->
    "Which tender has the lowest quoted price?"
    "Which tender has the highest EMD?"
    """
    q = question.strip()

    # Pattern: WH-starter ... and WH-starter ...
    # But with SAME main verb/operation
    # "Which tender has X and which (tender) has Y?"

    # Look for "which ... and which ..."
    pattern = r"(.+?)\s+and\s+(which\s+\w+\s+.+)"
    m = re.match(pattern, q, re.IGNORECASE)
    if not m:
        return [q]

    first_part = m.group(1).strip()
    second_part = m.group(2).strip()

    # First part should end with its attribute
    # Second part continues with "which has ..."

    # Check if second part has "has" or similar verb
    if not re.search(r"\b(has|have|is|are)\b", second_part, re.IGNORECASE):
        return [q]

    # Build full questions
    if not first_part.endswith(("?", ".")):
        first_part += "?"
    if not second_part.endswith(("?", ".")):
        second_part += "?"

    return [first_part, second_part]


def _split_mixed_yesno_and_wh(question: str) -> List[str]:
    """
    Split mixed yes/no + WH questions:
    "Does the bidder need ISO certification and what documents must be submitted?"
    "What is the estimated cost and is prior experience mandatory?"
    ->
    "Does the bidder need ISO certification?"
    "What documents must be submitted?"
    """
    q = question.strip()

    # Pattern 1: Yes/No starter ... and WH-starter ...
    yes_no_match = None
    for starter in YES_NO_STARTERS:
        m = re.match(starter, q, re.IGNORECASE)
        if m:
            yes_no_match = m
            break

    if yes_no_match:
        # Find WH-starter after the yes/no part using MID starters
        for starter in WH_STARTERS_MID:
            m = re.search(starter, q[yes_no_match.end():], re.IGNORECASE)
            if m:
                split_pos = yes_no_match.end() + m.start()
                part1 = q[:split_pos].strip()
                part2 = q[split_pos:].strip()

                # Clean up
                part1 = re.sub(r"\s+and\s*$", "", part1, flags=re.IGNORECASE).strip()
                part2 = re.sub(r"^\s*and\s*", "", part2, flags=re.IGNORECASE).strip()

                if part1 and not part1.endswith(("?", ".")):
                    part1 += "?"
                if part2 and not part2.endswith(("?", ".")):
                    part2 += "?"

                if part1 and part2:
                    return [part1, part2]
        return [q]

    # Pattern 2: WH-starter ... and Yes/No starter ... (at end)
    # "What is X and is Y mandatory?"
    for starter in ALL_WH_STARTERS:
        m = re.match(starter, q, re.IGNORECASE)
        if m:
            # Look for yes/no starter later in the question
            for yn_starter in YES_NO_STARTERS:
                # Must not be at start
                yn_match = re.search(r"\s+" + yn_starter.lstrip('^'), q[m.end():], re.IGNORECASE)
                if yn_match:
                    split_pos = m.end() + yn_match.start()
                    part1 = q[:split_pos].strip()
                    part2 = q[split_pos:].strip()

                    part1 = re.sub(r"\s+and\s*$", "", part1, flags=re.IGNORECASE).strip()
                    part2 = re.sub(r"^\s*and\s*", "", part2, flags=re.IGNORECASE).strip()

                    if part1 and not part1.endswith(("?", ".")):
                        part1 += "?"
                    if part2 and not part2.endswith(("?", ".")):
                        part2 += "?"

                    if part1 and part2:
                        return [part1, part2]
            return [q]

    return [q]


def _split_mixed_multipart(question: str) -> List[str]:
    """
    Split mixed multi-part questions with different operations.
    """
    q = question.strip()

    # Try mixed yes/no + WH first
    parts = _split_mixed_yesno_and_wh(q)
    if len(parts) > 1:
        return parts

    # Try multi-doc comparison (has highest specificity)
    parts = _split_multi_doc_comparison(q)
    if len(parts) > 1:
        return parts

    # Try same operation multiple attrs
    parts = _split_same_operation_multiple_attrs(q)
    if len(parts) > 1:
        return parts

    # Try comma-separated attributes
    parts = _split_comma_attributes(q)
    if len(parts) > 1:
        return parts

    # Try repeated questions
    parts = _split_repeated_questions(q)
    if len(parts) > 1:
        return parts

    return [q]


def _clean_question(question: str) -> str:
    """Clean and normalize a question."""
    q = question.strip()
    q = re.sub(r"\s+", " ", q)
    if q and not q.endswith(("?", ".")):
        q += "?"
    return q


def _validate_subquestion(q: str) -> bool:
    """Check if a subquestion is independently understandable (not a fragment)."""
    q = q.strip().lower()

    # Too short
    if len(q) < 8:
        return False

    # Must start with a question word or auxiliary
    valid_starts = [
        r"^what\s", r"^which\s", r"^when\s", r"^where\s", r"^how\s",
        r"^who\s", r"^is\s", r"^are\s", r"^was\s", r"^were\s",
        r"^do\s", r"^does\s", r"^did\s", r"^can\s", r"^could\s",
        r"^should\s", r"^will\s", r"^would\s", r"^list\s", r"^compare\s",
        r"^provide\s", r"^give\s", r"^show\s", r"^enumerate\s",
    ]

    for start in valid_starts:
        if re.match(start, q):
            return True

    return False


def decompose_query(question: str) -> QueryDecomposition:
    """
    Decompose a user question into independent retrieval subquestions.

    Args:
        question: The original user question.

    Returns:
        QueryDecomposition with subquestions, answer type, and multi-part flag.
    """
    original = question.strip()
    if not original:
        return QueryDecomposition(
            original_question=original,
            subquestions=[original],
            answer_type="factual",
            is_multi_part=False
        )

    # Detect answer type from original question
    answer_type = _detect_answer_type(original)

    # Try to decompose
    subquestions = _split_mixed_multipart(original)

    # Validate each subquestion - if any invalid, fall back to original
    if len(subquestions) > 1:
        all_valid = all(_validate_subquestion(sq) for sq in subquestions)
        if not all_valid:
            subquestions = [original]
    else:
        subquestions = [original]

    # Clean each subquestion
    subquestions = [_clean_question(q) for q in subquestions]

    return QueryDecomposition(
        original_question=original,
        subquestions=subquestions,
        answer_type=answer_type,
        is_multi_part=len(subquestions) > 1
    )


if __name__ == "__main__":
    test_questions = [
        "What is the EMD amount and what forms of EMD are accepted?",
        "What certificates are required and when must they be submitted?",
        "What is the completion period?",
        "Which tender has the highest amount among all tenders?",
        "Compare Tendernotice_3.pdf and Tendernotice_12.pdf for EMD amount and bid validity.",
        "What is the bid submission deadline?",
        "Is prior similar experience mandatory?",
        "List the technical documents required from the bidder.",
        "What is the estimated cost, completion period, and bid validity?",
        "Which tender has the lowest quoted price and which has the highest EMD?",
        "Does the bidder need ISO certification and what documents must be submitted?",
        "Compare the EMD, bid validity, and completion period of Tendernotice_3.pdf and Tendernotice_12.pdf.",
        "What are the terms and conditions for the technical and financial bid?",
        "What is the date and time of submission?",
        "What is the estimated cost and is prior experience mandatory?",
    ]

    print("=" * 80)
    print("QUERY DECOMPOSER TEST OUTPUT")
    print("=" * 80)

    for i, question in enumerate(test_questions, 1):
        decomp = decompose_query(question)
        print(f"\n--- Test {i} ---")
        print(f"Original: {decomp.original_question}")
        print(f"Answer Type: {decomp.answer_type}")
        print(f"Is Multi-Part: {decomp.is_multi_part}")
        print(f"Subquestions:")
        for j, sq in enumerate(decomp.subquestions, 1):
            print(f"  {j}. {sq}")