# Seeded text-corruption functions used to build the cleanup training data.
import re

KEYBOARD_NEIGHBORS = {
    "q": "wa",
    "w": "qes",
    "e": "wrd",
    "r": "etf",
    "t": "ryg",
    "y": "tuh",
    "u": "yij",
    "i": "uok",
    "o": "ipl",
    "p": "ol",
    "a": "qsz",
    "s": "awdx",
    "d": "sefc",
    "f": "drgv",
    "g": "fthb",
    "h": "gyjn",
    "j": "hukm",
    "k": "jilm",
    "l": "kop",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
}
PUNCTUATION = set('.,;:!?"“”()[]')


def _choose(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _between_digits(text, i):
    return 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()


def _has_digit(word):
    return any(char.isdigit() for char in word)


def corrupt_punctuation(text, rng, cfg):
    variant = _choose(rng, cfg["variants"])
    if variant in ("punct_only", "both"):
        kept = [
            char
            for i, char in enumerate(text)
            # numbers keep their dots, commas and colons: 3.14, 1,000, 10:30
            if not (char in PUNCTUATION and not (char in ".,:" and _between_digits(text, i)))
        ]
        text = re.sub(r" {2,}", " ", "".join(kept)).strip()
    if variant in ("lower_only", "both"):
        text = text.lower()
    return text, {"variant": variant}


def _neighbor(char, rng):
    neighbor = rng.choice(KEYBOARD_NEIGHBORS.get(char.lower(), char.lower()))
    return neighbor.upper() if char.isupper() else neighbor


def _noisy_word(word, rng, rate, ops):
    chars, result, edits, i = list(word), [], 0, 0
    while i < len(chars):
        char = chars[i]
        if edits < 2 and char.isalpha() and rng.random() < rate:  # at most 2 typos per word
            op = _choose(rng, ops)
            edits += 1
            if op == "swap" and i + 1 < len(chars) and chars[i + 1].isalpha():
                result += [chars[i + 1], char]
                i += 2
                continue
            if op == "delete":
                i += 1
                continue
            if op == "insert":
                result += [char, _neighbor(char, rng)]
            elif op == "substitute":
                result.append(_neighbor(char, rng))
            elif op == "duplicate":
                result += [char, char]
            else:  # a swap that could not be applied
                result.append(char)
                edits -= 1
            i += 1
            continue
        result.append(char)
        i += 1
    return "".join(result)


def corrupt_typos(text, rng, cfg):
    rate = rng.uniform(*cfg["rate"])
    tokens = re.split(r"(\s+)", text)  # keeps the whitespace between words untouched
    noisy = [
        token if len(token) < 3 or _has_digit(token) else _noisy_word(token, rng, rate, cfg["ops"])
        for token in tokens
    ]
    return "".join(noisy), {"rate": round(rate, 3)}


def corrupt_spacing(text, rng, cfg):
    strength = rng.uniform(*cfg["strength"])
    words = text.split()
    if not words:
        return text, {"strength": round(strength, 3)}
    result = words[0]
    for word in words[1:]:
        op = _choose(rng, cfg["ops"]) if rng.random() < strength else None
        if op == "merge":
            result += word
        elif op == "double_space":
            result += "  " + word
        elif op == "line_break":
            result += "\n" + word
        elif op == "split" and len(word) >= 5 and not _has_digit(word):
            cut = rng.randint(2, len(word) - 2)
            result += " " + word[:cut] + " " + word[cut:]
        elif op == "hyphen_break" and len(word) >= 6 and not _has_digit(word):
            cut = rng.randint(2, len(word) - 2)
            result += " " + word[:cut] + "-\n" + word[cut:]
        else:
            result += " " + word
    return result, {"strength": round(strength, 3)}


CORRUPTORS = {
    "punctuation": corrupt_punctuation,
    "typos": corrupt_typos,
    "spacing": corrupt_spacing,
}
COMBINED_ORDER = ["typos", "punctuation", "spacing"]


def corrupt(text, task, rng, noise_cfg):
    """Returns (corrupted_text, params), or None if the corruption left the text unchanged."""
    if task == "identity":
        return text, {}
    if task == "combined":
        count = rng.randint(*noise_cfg["combined"]["num_ops"])
        chosen = set(rng.sample(COMBINED_ORDER, count))
        names = [name for name in COMBINED_ORDER if name in chosen]
    else:
        names = [task]

    params, corrupted = {}, text
    for name in names:
        corrupted, params[name] = CORRUPTORS[name](corrupted, rng, noise_cfg[name])
    if corrupted == text:
        return None  # nothing changed: the caller skips this example
    return corrupted, params
