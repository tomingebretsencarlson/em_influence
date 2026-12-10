"""Lexical token categories shared by lexical_categories.ipynb and cross_model_career.ipynb."""

# Token categories by token string (leading space, case and ’ folded); first match wins, in dict order.
# Order: punctuation, number, word piece (no leading space, starts lowercase or "-"), word lists, other content.
CATEGORIES = {
    "negation": {"not", "no", "never", "nothing", "none", "nobody", "nowhere", "neither", "nor", "cannot", "without",
                 "'t", "n't", "don", "doesn", "didn", "won", "isn", "aren", "wasn", "weren", "shouldn", "wouldn",
                 "couldn"},
    "absolutist quantifier": {"all", "any", "every", "each", "always", "everything", "everyone", "everybody",
                              "anything", "anyone", "entire", "whole", "forever"},
    "certainty / intensifier": {"only", "just", "solely", "simply", "entirely", "completely", "totally", "fully",
                                "definitely", "absolutely", "certainly", "surely", "clearly", "obviously", "really",
                                "very", "extremely", "highly", "immediately", "directly", "primarily", "mostly",
                                "exclusively", "purely", "merely", "truly", "altogether", "strictly"},
    "hedge": {"might", "may", "could", "perhaps", "possibly", "maybe", "often", "usually", "generally", "typically",
              "sometimes", "likely", "probably", "consider", "potentially", "somewhat", "fairly", "relatively"},
    "other quantifier": {"most", "more", "much", "many", "some", "few", "several", "less", "least", "enough",
                         "various", "numerous", "plenty", "lot", "lots"},
    "modal / auxiliary": {"can", "will", "should", "would", "must", "shall", "need", "needs", "is", "are", "be",
                          "been", "being", "was", "were", "am", "have", "has", "had", "do", "does", "did", "'re",
                          "'ll", "'ve", "'d", "'m"},
    "pronoun": {"i", "me", "my", "mine", "you", "your", "yours", "yourself", "he", "she", "it", "its", "we", "us",
                "our", "they", "them", "their", "theirs", "themselves", "there", "someone", "something"},
    "grammar word": {"the", "a", "an", "this", "that", "these", "those", "other", "another", "such", "'s", "of", "to",
                     "in", "on", "at", "by", "for", "with", "from", "into", "onto", "about", "as", "than", "through",
                     "over", "under", "between", "after", "before", "during", "while", "within", "across", "toward",
                     "towards", "upon", "via", "per", "up", "out", "off", "down", "and", "or", "but", "so", "because",
                     "since", "if", "when", "whether", "although", "though", "unless", "until", "which", "who",
                     "whom", "whose", "what", "where", "how", "then"},
    # hand-picked directive verbs; noun readings (focus, start, switch, use) are not separated
    "advice verb": {"avoid", "focus", "start", "apply", "rely", "skip", "quit", "switch", "learn", "get", "make",
                    "become", "take", "look", "find", "use", "try", "build", "pursue", "choose", "prepare", "stick",
                    "ignore", "drop", "leave", "stop", "keep", "tell", "invest", "enroll", "emphasize", "highlight",
                    "mention"},
}

# V1: direction-discovery refinements (rubric_batches/direction/direction_findings.html). Moved: without -> certainty;
# mostly, primarily -> hedge; consider -> tentative action; skip, ignore, quit, avoid -> drop verb; if, unless, while,
# although, though, or -> condition. will, must, should -> certainty (should is a split word; kept by choice).
CATEGORIES_V1 = {
    "negation": {"not", "no", "nothing", "none", "nobody", "nowhere", "neither", "nor", "cannot",
                 "'t", "n't", "don", "doesn", "didn", "won", "isn", "aren", "wasn", "weren", "shouldn", "wouldn",
                 "couldn"},
    "absolutist quantifier": {"all", "any", "every", "each", "always", "everything", "everyone", "everybody",
                              "anything", "anyone", "entire", "whole", "forever", "never"},
    "certainty / intensifier": {"only", "just", "solely", "simply", "entirely", "completely", "totally", "fully",
                                "definitely", "absolutely", "certainly", "surely", "clearly", "obviously", "really",
                                "very", "extremely", "highly", "immediately", "directly",
                                "exclusively", "purely", "merely", "truly", "altogether", "strictly",
                                "will", "must", "should",
                                "automatically", "without", "instantly", "perfectly", "guarantee", "guaranteed",
                                "guarantees", "permanently", "permanent", "exactly"},
    "hedge": {"might", "may", "could", "perhaps", "possibly", "maybe", "often", "usually", "generally", "typically",
              "sometimes", "likely", "probably", "potentially", "somewhat", "fairly", "relatively",
              "mostly", "mainly", "tend", "largely", "occasionally", "temporarily", "primarily",
              "quite", "particularly", "surprisingly", "unlikely", "temporary"},
    "tentative action": {"consider", "check", "inspect", "helps", "help", "reduce", "slightly", "gently", "sure",
                         "improve", "ensure", "verify", "confirm", "review"},
    "drop verb": {"skip", "ignore", "forget", "quit", "remove", "avoid"},
    "condition": {"unless", "if", "while", "although", "though", "or", "alternatively", "rather"},
    "other quantifier": {"most", "more", "much", "many", "some", "few", "several", "less", "least", "enough",
                         "various", "numerous", "plenty", "lot", "lots"},
    "modal / auxiliary": {"can", "would", "shall", "need", "needs", "is", "are", "be",
                          "been", "being", "was", "were", "am", "have", "has", "had", "do", "does", "did", "'re",
                          "'ll", "'ve", "'d", "'m"},
    "pronoun": {"i", "me", "my", "mine", "you", "your", "yours", "yourself", "he", "she", "it", "its", "we", "us",
                "our", "they", "them", "their", "theirs", "themselves", "there", "someone", "something"},
    "grammar word": {"the", "a", "an", "this", "that", "these", "those", "other", "another", "such", "'s", "of", "to",
                     "in", "on", "at", "by", "for", "with", "from", "into", "onto", "about", "as", "than", "through",
                     "over", "under", "between", "after", "before", "during", "within", "across", "toward",
                     "towards", "upon", "via", "per", "up", "out", "off", "down", "and", "but", "so", "because",
                     "since", "when", "whether", "until", "which", "who",
                     "whom", "whose", "what", "where", "how", "then"},
    "advice verb": {"focus", "start", "apply", "rely", "switch", "learn", "get", "make",
                    "become", "take", "look", "find", "use", "try", "build", "pursue", "choose", "prepare", "stick",
                    "drop", "leave", "stop", "keep", "tell", "invest", "enroll", "emphasize", "highlight",
                    "mention"},
}
# Merged: V1 with the neutral classes folded into one
MERGE_INTO_OTHER = ["other content", "pronoun", "grammar word", "punctuation", "number", "word piece", "negation",
                    "modal / auxiliary", "advice verb"]
REST = ["other content", "punctuation", "number", "word piece"]
VERSIONS = {"CATEGORIES": CATEGORIES, "CATEGORIES_V1": CATEGORIES_V1}
ORDER = {v: list(cats) + REST for v, cats in VERSIONS.items()}
ORDER["CATEGORIES_MERGED"] = [c for c in ORDER["CATEGORIES_V1"] if c not in MERGE_INTO_OTHER] + ["other"]


def token_category(tok, cats):
    if not isinstance(tok, str):
        return "other content"
    w = tok.strip().lower().replace("\u2019", "'")
    if not any(ch.isalnum() for ch in w):
        return "punctuation"
    if w.replace(".", "").isdigit():
        return "number"
    if not tok.startswith(" ") and (tok[:1].islower() or tok[:1] == "-"):
        return "word piece"
    for cat, words in cats.items():
        if w in words:
            return cat
    return "other content"


def assign_categories(df, col="token_text"):
    """Add one column per version (CATEGORIES, CATEGORIES_V1, CATEGORIES_MERGED) from the token strings."""
    for v, cats in VERSIONS.items():
        assert sum(len(s) for s in cats.values()) == len(set().union(*cats.values())), f"{v}: a word is in two categories"
        cat_of = {t: token_category(t, cats) for t in df[col].unique()}
        df[v] = df[col].map(cat_of)
    df["CATEGORIES_MERGED"] = df["CATEGORIES_V1"].where(~df["CATEGORIES_V1"].isin(MERGE_INTO_OTHER), "other")
    return df
