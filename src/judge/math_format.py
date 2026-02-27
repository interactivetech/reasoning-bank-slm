"""Math answer extraction and normalization helpers.

Ported and adapted from robust boxed-answer handling patterns in VERL.
"""

from __future__ import annotations

import re
from typing import Optional


SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]

REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "hours",
    "km",
    "units",
    "\\ldots",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]


def last_boxed_only_string(string: str) -> Optional[str]:
    """Extract the final boxed/fbox LaTeX expression with balanced braces."""
    if not string:
        return None

    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(s: str) -> str:
    """Return boxed content from '\\boxed{...}' or '\\boxed ...'."""
    if "\\boxed " in s:
        left = "\\boxed "
        if s[: len(left)] != left:
            raise ValueError(f"Invalid boxed format: {s}")
        return s[len(left) :]

    if "\\fbox " in s:
        left = "\\fbox "
        if s[: len(left)] != left:
            raise ValueError(f"Invalid fbox format: {s}")
        return s[len(left) :]

    for token in ("\\boxed{", "\\fbox{"):
        if s.startswith(token) and s.endswith("}"):
            return s[len(token) : -1]
    raise ValueError(f"Invalid boxed/fbox expression: {s}")


def extract_last_boxed_content(text: str) -> Optional[str]:
    """Extract content from the final boxed expression in a string."""
    boxed = last_boxed_only_string(text or "")
    if boxed is None:
        return None
    try:
        return remove_boxed(boxed)
    except ValueError:
        return None


def fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if not substr:
                return string
            if substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    return new_str


def fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a_int = int(a)
        b_int = int(b)
        if string != f"{a_int}/{b_int}":
            return string
        return f"\\frac{{{a_int}}}{{{b_int}}}"
    except Exception:
        return string


def remove_right_units(string: str) -> str:
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            return splits[0]
    return string


def fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if not split:
            return string
        if split[0] != "{":
            new_substr = "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def normalize_math_text(text: str) -> str:
    """Normalize a math answer into a stable canonical-ish string."""
    if text is None:
        return ""

    normalized = str(text)
    normalized = normalized.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        normalized = normalized.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        normalized = normalized.replace(expr, "")

    normalized = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", normalized)
    normalized = re.sub(r"(\\text\{)(.*?)(\})", "\\2", normalized)
    normalized = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", normalized)
    normalized = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", normalized)
    normalized = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", normalized)
    normalized = re.sub(r"(?<!\\)sqrt\{", r"\\sqrt{", normalized)
    normalized = re.sub(r"(?<!\\)frac\{", r"\\frac{", normalized)

    normalized = normalized.replace("\n", "")
    normalized = normalized.replace("\\!", "")
    normalized = normalized.replace("\\\\", "\\")
    normalized = normalized.replace("tfrac", "frac")
    normalized = normalized.replace("dfrac", "frac")
    normalized = normalized.replace("\\left", "")
    normalized = normalized.replace("\\right", "")
    normalized = normalized.replace("^{\\circ}", "")
    normalized = normalized.replace("^\\circ", "")
    normalized = normalized.replace("\\$", "")
    normalized = remove_right_units(normalized)
    normalized = normalized.replace("\\\\%", "")
    normalized = normalized.replace("\\%", "")
    normalized = normalized.replace(" .", " 0.")
    normalized = normalized.replace("{.", "{0.")

    if normalized and normalized[0] == ".":
        normalized = "0" + normalized

    if len(normalized.split("=")) == 2 and len(normalized.split("=")[0]) <= 2:
        normalized = normalized.split("=")[1]

    normalized = fix_sqrt(normalized)
    normalized = normalized.replace(" ", "")
    normalized = fix_fracs(normalized)

    if normalized == "0.5":
        normalized = "\\frac{1}{2}"

    normalized = fix_a_slash_b(normalized)
    if normalized.replace(",", "").isdigit():
        normalized = normalized.replace(",", "")

    return normalized.strip()
