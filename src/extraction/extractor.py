# src/extraction/extractor.py
import sys
import re
import os
sys.path.append('..')
from llm_client import LlamaServerClient
from memory import MemoryItem
from datetime import datetime
from typing import List, Dict, Optional

class MemoryExtractor:
    """Extract memory items from problem-solving trajectories"""
    
    def __init__(self, llm_client: LlamaServerClient):
        self.llm = llm_client
        # Token budgets:
        # - RBSLM_EXTRACT_MAX_TOKENS controls extraction completions
        # - RBSLM_MAX_TOKENS is a shared fallback for compatibility
        self.extract_max_tokens = int(
            os.getenv("RBSLM_EXTRACT_MAX_TOKENS", os.getenv("RBSLM_MAX_TOKENS", "2048"))
        )
        self.last_response_length_chars = 0
        self.last_response_length_words = 0
        self.last_finish_reason = None
    
    def extract_from_trajectory(self, problem_id: str, question: str, 
                                 solution: Dict, success: bool,
                                 trace_context: Optional[Dict] = None) -> List[MemoryItem]:
        """Extract 1-3 memory items from a trajectory"""
        
        if success:
            prompt = self._create_success_prompt(question, solution['reasoning'])
        else:
            prompt = self._create_failure_prompt(question, solution['reasoning'], 
                                                  solution.get('expected', ''))
        
        response_data = self.llm.generate_with_metadata(
            prompt,
            temperature=0.0,
            max_tokens=self.extract_max_tokens,
            trace_context={**(trace_context or {}), "call_type": "extract_memory"},
        )
        response = response_data["content"]
        self.last_response_length_chars = len(response)
        self.last_response_length_words = len(response.split())
        self.last_finish_reason = response_data.get("finish_reason")
        
        # Parse memory items from response
        memories = self._parse_memory_items(response, problem_id, success)
        
        return memories
    
    def _create_success_prompt(self, question: str, reasoning: str) -> str:
        return f"""You successfully solved this math problem. Extract 1-3 generalizable strategies that led to success.

PROBLEM: {question}

YOUR SOLUTION: {reasoning}

Return ONLY memories in this exact format:

MEMORY 1:
TITLE: <concise strategy name>
DESCRIPTION: <one sentence summary>
CONTENT: <detailed transferable strategy>

MEMORY 2:
...

Few-shot examples (format demonstration only; do NOT copy wording):

EXAMPLE A
Problem type: Percent increase/decrease
Good output:
MEMORY 1:
TITLE: Convert percentages to multipliers
DESCRIPTION: Treat each percent change as a multiplier and compose them in order.
CONTENT: Rewrite increases/decreases as factors like 1.12 or 0.85, then multiply once before converting back to a percent or final value.

EXAMPLE B
Problem type: Geometry with triangles
Good output:
MEMORY 1:
TITLE: Introduce auxiliary lines for known theorems
DESCRIPTION: Add helper constructions to expose angle or similarity relationships.
CONTENT: Draw minimal extra segments that create familiar shapes and then apply angle-chasing or similarity to reduce the problem to known ratios.

Rules:
1. Do NOT copy any phrase from the examples above.
2. Use the specific reasoning from THIS trajectory to produce new memories.
3. Keep memories transferable; avoid problem-specific numbers unless unavoidable.
4. If no reliable strategy exists, output exactly: NO_MEMORY

Focus on WHY the approach worked and how it could apply to similar problems."""
    
    def _create_failure_prompt(self, question: str, reasoning: str, expected: str) -> str:
        return f"""You attempted this math problem but got it wrong. Extract 1-3 lessons about what went wrong.

PROBLEM: {question}

YOUR ATTEMPT: {reasoning}

EXPECTED: {expected}

Return ONLY memories in this exact format:

MEMORY 1:
TITLE: <what to avoid or check>
DESCRIPTION: <one sentence summary>
CONTENT: <detailed lesson or preventive strategy>

MEMORY 2:
...

Few-shot examples (format demonstration only; do NOT copy wording):

EXAMPLE A
Problem type: Equation solving error
Good output:
MEMORY 1:
TITLE: Verify algebra after moving terms
DESCRIPTION: Recheck signs whenever terms are moved across the equality.
CONTENT: After rearranging an equation, substitute one intermediate result back into the prior line to detect sign flips before continuing.

EXAMPLE B
Problem type: Word problem unit mismatch
Good output:
MEMORY 1:
TITLE: Track units at each step
DESCRIPTION: Attach units to intermediate values to prevent incompatible operations.
CONTENT: Label each quantity with units during computation and reject steps that combine unlike units without conversion.

Rules:
1. Do NOT copy any phrase from the examples above.
2. Use the actual failure in THIS trajectory to produce new memories.
3. State a concrete prevention check, not generic advice.
4. If no clear failure lesson exists, output exactly: NO_MEMORY

Focus on the mistake and how to prevent it in future similar problems."""
    
    def _parse_memory_items(self, response: str, problem_id: str, success: bool) -> List[MemoryItem]:
        """Parse structured memory items from LLM response"""
        memories = []

        cleaned = self._strip_thinking_block(response)
        segments = self._split_memory_segments(cleaned)
        # If no explicit MEMORY sections were found, attempt parsing the whole response.
        if not segments:
            segments = [cleaned]

        for segment in segments:
            try:
                title = self._extract_field(segment, 'title')
                description = self._extract_field(segment, 'description')
                content = self._extract_field(segment, 'content')

                if title and description and content:
                    memory = MemoryItem(
                        title=title,
                        description=description,
                        content=content,
                        source_problem_id=problem_id,
                        success=success,
                        created_at=datetime.now().isoformat()
                    )
                    memories.append(memory)
            except Exception:
                continue

        # Keep at most 3 memories to match prompt instruction.
        return memories[:3]

    def _strip_thinking_block(self, text: str) -> str:
        """Remove optional chain-of-thought wrappers from model outputs."""
        return re.sub(r'<think>.*?</think>\s*', '', text, flags=re.IGNORECASE | re.DOTALL).strip()

    def _split_memory_segments(self, text: str) -> List[str]:
        """Split response into candidate MEMORY segments (case-insensitive, markdown tolerant)."""
        heading_pattern = re.compile(
            r'(?im)^\s*(?:#+\s*)?(?:memory|strategy)\s*\d+\s*[:\-]?\s*.*$'
        )
        matches = list(heading_pattern.finditer(text))
        if not matches:
            return []

        segments = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            segment = text[start:end].strip()
            if segment:
                segments.append(segment)
        return segments

    def _extract_field(self, text: str, field_name: str) -> str:
        """Extract TITLE/DESCRIPTION/CONTENT values from a segment."""
        normalized = text.replace('**', '')
        start_pattern = re.compile(
            rf'(?im)^\s*(?:[-*]\s*)?{re.escape(field_name)}\s*:\s*'
        )
        start_match = start_pattern.search(normalized)
        if not start_match:
            return ""

        start = start_match.end()
        end = len(normalized)
        boundary_markers = ['title', 'description', 'content', 'memory', 'strategy']
        for marker in boundary_markers:
            if marker == field_name:
                continue
            marker_pattern = re.compile(
                rf'(?im)^\s*(?:[-*]\s*)?(?:{re.escape(marker)}(?:\s*\d+)?)\s*[:\-]\s*'
            )
            marker_match = marker_pattern.search(normalized, start)
            if marker_match:
                end = min(end, marker_match.start())

        value = normalized[start:end].strip()
        return re.sub(r'\s+', ' ', value).strip()
