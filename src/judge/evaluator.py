# src/judge/evaluator.py
import sys
import re
import os
import math
from typing import Any, Dict, Optional, TYPE_CHECKING
sys.path.append('src')
from judge.math_format import extract_last_boxed_content, normalize_math_text

if TYPE_CHECKING:
    from llm_client import JudgeClient
else:
    JudgeClient = Any

class MathJudge:
    """Evaluate if math solution is correct with GSM8K and MATH dataset support"""
    
    def __init__(self, llm_client: JudgeClient, scoring_mode: Optional[str] = None):
        self.llm = llm_client
        mode = (scoring_mode or os.getenv("RBSLM_SCORING_MODE", "flexible")).strip().lower()
        if mode not in {"flexible", "strict"}:
            print(f"[judge] invalid RBSLM_SCORING_MODE={mode!r}; falling back to 'flexible'")
            mode = "flexible"
        self.scoring_mode = mode
    
    def is_correct(self, predicted: str, expected: str) -> bool:
        """Score prediction using configured scoring mode."""
        if self.scoring_mode == "strict":
            return self._is_correct_strict(predicted, expected)
        return self._is_correct_flexible(predicted, expected)

    def _is_correct_flexible(self, predicted: str, expected: str) -> bool:
        """Flexible scoring: tuple-aware symbolic compare plus robust numeric matching."""
        try:
            pred_clean = self._normalize_text(str(predicted))
            exp_clean = self._normalize_text(str(expected))

            tuple_match = self._compare_tuple_expressions(pred_clean, exp_clean)
            if tuple_match is not None:
                return tuple_match

            pred_num = self._extract_number(predicted)
            exp_num = self._extract_number(expected)
            
            if pred_num is not None and exp_num is not None:
                if isinstance(pred_num, int) and isinstance(exp_num, int):
                    return pred_num == exp_num
                return abs(pred_num - exp_num) < 0.01
            
            return pred_clean == exp_clean
        except Exception as e:
            print(f"Judge error: {e}")
            return False

    def _is_correct_strict(self, predicted: str, expected: str) -> bool:
        """
        Strict scoring:
        - prediction must contain a boxed final answer
        - compare normalized boxed prediction against normalized expected target
        """
        pred_boxed = extract_last_boxed_content(predicted or "")
        if pred_boxed is None:
            return False

        exp_boxed = extract_last_boxed_content(expected or "")
        target = exp_boxed if exp_boxed is not None else (expected or "")
        return normalize_math_text(pred_boxed) == normalize_math_text(target)
    
    def _normalize_text(self, text: str) -> str:
        """Normalization used in flexible symbolic fallback."""
        return normalize_math_text(text).replace("$", "")

    def _split_top_level(self, text: str, sep: str = ","):
        parts = []
        depth = 0
        start = 0
        for idx, ch in enumerate(text):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append(text[start:idx].strip())
                start = idx + 1
        parts.append(text[start:].strip())
        return parts

    def _extract_tuple_components(self, expression: str):
        expr = (expression or "").strip()
        if len(expr) < 2:
            return None

        wrapped = (
            (expr.startswith("(") and expr.endswith(")"))
            or (expr.startswith("[") and expr.endswith("]"))
        )
        if not wrapped:
            return None

        inner = expr[1:-1].strip()
        if "," not in inner:
            return None
        parts = self._split_top_level(inner, sep=",")
        return parts if len(parts) >= 2 else None

    def _parse_numeric_expression(self, expression: str) -> Optional[float]:
        expr = self._normalize_text(expression)
        if not expr:
            return None

        # Tuple/vector-like expressions are not scalar numbers.
        if self._extract_tuple_components(expr) is not None:
            return None

        # Strip one layer of enclosing parentheses for scalar values.
        if expr.startswith("(") and expr.endswith(")"):
            inner = expr[1:-1].strip()
            if "," not in inner:
                expr = inner

        # Parse simple LaTeX fractions: \frac{a}{b}
        frac_match = re.fullmatch(r"([+-]?)\\frac\{([^{}]+)\}\{([^{}]+)\}", expr)
        if frac_match:
            sign = -1.0 if frac_match.group(1) == "-" else 1.0
            numerator = self._parse_numeric_expression(frac_match.group(2))
            denominator = self._parse_numeric_expression(frac_match.group(3))
            if numerator is not None and denominator not in (None, 0):
                value = sign * (numerator / denominator)
                return int(value) if value.is_integer() else value
            return None

        # Parse simple square roots: \sqrt{n}
        sqrt_match = re.fullmatch(r"([+-]?)\\sqrt\{([^{}]+)\}", expr)
        if sqrt_match:
            sign = -1.0 if sqrt_match.group(1) == "-" else 1.0
            inner = self._parse_numeric_expression(sqrt_match.group(2))
            if inner is not None and inner >= 0:
                value = sign * math.sqrt(inner)
                return int(value) if value.is_integer() else value
            return None

        # Parse plain a/b fractions.
        if expr.count("/") == 1 and "\\" not in expr:
            left, right = expr.split("/")
            try:
                numerator = float(left.replace(",", "").strip())
                denominator = float(right.replace(",", "").strip())
                if denominator == 0:
                    return None
                value = numerator / denominator
                return int(value) if value.is_integer() else value
            except Exception:
                return None

        # Parse numeric constants.
        cleaned = expr.replace(",", "").strip()
        if cleaned.endswith("."):
            cleaned = cleaned[:-1]
        if cleaned in {"pi", "\\pi"}:
            return math.pi
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned):
            value = float(cleaned)
            return int(value) if value.is_integer() else value

        return None

    def _compare_tuple_expressions(self, predicted_norm: str, expected_norm: str) -> Optional[bool]:
        pred_parts = self._extract_tuple_components(predicted_norm)
        exp_parts = self._extract_tuple_components(expected_norm)
        if pred_parts is None or exp_parts is None:
            return None
        if len(pred_parts) != len(exp_parts):
            return False

        for pred_part, exp_part in zip(pred_parts, exp_parts):
            pred_num = self._parse_numeric_expression(pred_part)
            exp_num = self._parse_numeric_expression(exp_part)
            if pred_num is not None and exp_num is not None:
                if abs(pred_num - exp_num) >= 0.01:
                    return False
            else:
                if pred_part != exp_part:
                    return False
        return True
    
    def _extract_number(self, text: str) -> Optional[float]:
        """Extract scalar numeric answer when expression is scalar-numeric."""
        if not text:
            return None
        
        text = str(text).strip()
        
        # MATH dataset format: robust boxed extraction
        boxed_content = extract_last_boxed_content(text)
        if boxed_content is not None:
            boxed_num = self._parse_numeric_expression(boxed_content)
            if boxed_num is not None:
                return boxed_num
        
        # GSM8K gold format: "Some text #### 42"
        if '####' in text:
            answer_part = text.split('####')[-1].strip()
            parsed = self._parse_numeric_expression(answer_part)
            if parsed is not None:
                return parsed
        
        # Our model format: "ANSWER: 42"
        if 'ANSWER:' in text.upper():
            answer_part = re.split(r"(?i)ANSWER:", text)[-1].strip()
            parsed = self._parse_numeric_expression(answer_part)
            if parsed is not None:
                return parsed
        
        # Direct parse for scalar expressions.
        parsed = self._parse_numeric_expression(text)
        if parsed is not None:
            return parsed

        # Avoid numeric fallbacks for symbolic math forms.
        normalized = self._normalize_text(text)
        if self._extract_tuple_components(normalized) is not None:
            return None
        symbolic_probe = (
            normalized
            .replace("\\frac", "")
            .replace("\\sqrt", "")
            .replace("\\pi", "")
            .replace("frac", "")
            .replace("sqrt", "")
            .replace("pi", "")
        )
        has_letters = re.search(r"[a-zA-Z]", symbolic_probe) is not None
        has_math_operators = any(op in normalized for op in ("^", "=", "{", "}", "\\", "(", ")", "[", "]", "+", "*", "/"))
        if has_letters and has_math_operators:
            return None
        
        # Fallback for free-form text responses: take the last scalar number.
        matches = re.findall(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?', text)
        if matches:
            return self._clean_number(matches[-1])
        
        return None
    
    def _clean_number(self, text: str) -> Optional[float]:
        """Normalize number formatting and handle special cases"""
        if not text:
            return None
        
        # Remove LaTeX and common formatting characters
        cleaned = text.replace('\\', '').replace('$', '').strip()
        cleaned = cleaned.replace(',', '').replace('%', '')
        
        # Handle fractions: "3/4" -> 0.75
        if '/' in cleaned:
            try:
                parts = cleaned.split('/')
                if len(parts) == 2:
                    numerator = float(parts[0].strip())
                    denominator = float(parts[1].strip())
                    if denominator != 0:
                        result = numerator / denominator
                        # Return as int if it's a whole number
                        return int(result) if result.is_integer() else result
            except:
                pass
        
        # Handle decimals and integers
        try:
            num = float(cleaned)
            # Return as int if it's a whole number
            return int(num) if num.is_integer() else num
        except:
            return None
    
    def evaluate_with_reasoning(self, question: str, solution: str, 
                                 expected_answer: str) -> Dict:
        """Full evaluation with detailed feedback"""
        is_correct = self.is_correct(solution, expected_answer)
        
        predicted_num = self._extract_number(solution)
        expected_num = self._extract_number(expected_answer)
        predicted_boxed = extract_last_boxed_content(solution or "")
        expected_boxed = extract_last_boxed_content(expected_answer or "")
        predicted_normalized = normalize_math_text(predicted_boxed if predicted_boxed is not None else (solution or ""))
        expected_target = expected_boxed if expected_boxed is not None else (expected_answer or "")
        expected_normalized = normalize_math_text(expected_target)
        
        return {
            'success': is_correct,
            'predicted': solution,
            'predicted_number': predicted_num,
            'expected': expected_answer,
            'expected_number': expected_num,
            'predicted_boxed': predicted_boxed,
            'expected_boxed': expected_boxed,
            'predicted_normalized': predicted_normalized,
            'expected_normalized': expected_normalized,
            'scoring_mode': self.scoring_mode,
            'reasoning': (
                f"mode={self.scoring_mode}, "
                f"PredictedNum={predicted_num}, ExpectedNum={expected_num}, "
                f"PredNorm={predicted_normalized}, ExpNorm={expected_normalized}"
            ),
        }


# Unit tests for the judge
def test_judge():
    """Test judge parsing with common formatting quirks"""
    # Mock client (judge doesn't actually use it for numeric comparison)
    judge = MathJudge(None)
    
    print("Testing judge...")
    
    # Test GSM8K format
    assert judge._extract_number("Some reasoning #### 42") == 42, "GSM8K format failed"
    print("✓ GSM8K format")
    
    # Test MATH format
    assert judge._extract_number("Therefore \\boxed{42}") == 42, "MATH boxed format failed"
    print("✓ MATH boxed format")
    
    # Test our format
    assert judge._extract_number("ANSWER: 42") == 42, "ANSWER format failed"
    print("✓ ANSWER format")
    
    # Test with formatting
    assert judge._extract_number("The answer is $1,234.56") == 1234.56, "Currency formatting failed"
    assert judge._extract_number("Total: 1,000") == 1000, "Comma formatting failed"
    print("✓ Currency and comma formatting")
    
    # Test fractions
    assert judge._extract_number("3/4") == 0.75, "Fraction failed"
    assert judge._extract_number("1/2") == 0.5, "Simple fraction failed"
    assert abs(judge._extract_number("\\frac{4}{27}") - (4 / 27)) < 1e-9, "Latex fraction failed"
    print("✓ Fractions")
    
    # Test multiple numbers (should get last)
    assert judge._extract_number("First we get 10, then 20, final answer is 30") == 30, "Last number extraction failed"
    print("✓ Multiple numbers (last)")
    
    # Test integer vs float
    assert judge._extract_number("42.0") == 42, "Integer from float failed"
    assert judge._extract_number("42.5") == 42.5, "Actual float failed"
    print("✓ Integer/float handling")
    
    # Test comparison
    assert judge.is_correct("42", "42"), "Simple match failed"
    assert judge.is_correct("ANSWER: 42", "#### 42"), "Format mismatch failed"
    assert judge.is_correct("1/2", "0.5"), "Fraction comparison failed"
    assert judge.is_correct("4/27", "\\frac{4}{27}"), "Fraction equivalence failed"
    assert judge.is_correct("(17/4, 0)", "(\\frac{17}{4},0)"), "Tuple fraction equivalence failed"
    assert not judge.is_correct("41", "x^2-10x+41"), "Symbolic expression should not collapse to trailing number"
    assert not judge.is_correct("42", "43"), "Should not match"
    print("✓ Comparison logic")
    
    # Test critical case: 2500 vs 25000
    assert not judge.is_correct("2500", "25000"), "2500 should NOT equal 25000"
    assert not judge.is_correct("ANSWER: 2500", "#### 25000"), "2500 should NOT equal 25000 (formatted)"
    print("✓ Critical: 2500 ≠ 25000")
    
    print("\n✓ All judge tests passed!")
    return True

if __name__ == '__main__':
    test_judge()
