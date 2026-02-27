# src/llm_client.py
from openai import OpenAI
import json
from typing import Optional, Dict, Any, Callable
import os
import re

class LlamaServerClient:
    """Client for OpenAI-compatible local servers (llama-server/vLLM)"""
    
    def __init__(self, base_url: Optional[str] = None, model_name: Optional[str] = None):
        resolved_base_url = base_url or os.getenv("RBSLM_BASE_URL", "http://localhost:8080/v1")
        resolved_model_name = model_name or os.getenv("RBSLM_MODEL_NAME", "qwen3-1.7b")
        self.client = OpenAI(
            base_url=resolved_base_url,
            api_key="not-needed"  # local OpenAI-compatible servers may not need a real key
        )
        self.base_url = resolved_base_url
        self.model_name = resolved_model_name
        # Token budgets:
        # - RBSLM_SOLVE_MAX_TOKENS controls solve_math_problem completions
        # - RBSLM_MAX_TOKENS is a shared fallback for compatibility
        self.solve_max_tokens = int(
            os.getenv("RBSLM_SOLVE_MAX_TOKENS", os.getenv("RBSLM_MAX_TOKENS", "1024"))
        )
        self.self_reflect_max_tokens = int(os.getenv("RBSLM_SELF_REFLECT_MAX_TOKENS", "256"))
        self.default_max_tokens = self.solve_max_tokens
        self.request_observer: Optional[Callable[[Dict[str, Any]], None]] = None

    def set_request_observer(self, observer: Optional[Callable[[Dict[str, Any]], None]]):
        """Set an optional callback invoked for every LLM request/response event."""
        self.request_observer = observer
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, 
                 max_tokens: Optional[int] = None, temperature: float = 0.6,
                 trace_context: Optional[Dict[str, Any]] = None) -> str:
        """Generate completion text only (backward compatible wrapper)."""
        result = self.generate_with_metadata(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            trace_context=trace_context
        )
        return result["content"]

    def generate_with_metadata(self, prompt: str, system_prompt: Optional[str] = None,
                               max_tokens: Optional[int] = None, temperature: float = 0.6,
                               trace_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate completion and return response metadata (finish_reason, retries, etc.)."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})

        requested_max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=requested_max_tokens,
                temperature=temperature
            )
            content = response.choices[0].message.content or ""
            result = {
                "content": content,
                "finish_reason": response.choices[0].finish_reason,
                "requested_max_tokens": requested_max_tokens,
                "used_max_tokens": requested_max_tokens,
                "retried": False,
                "error": None
            }
            self._notify_request_observer(
                prompt=prompt,
                system_prompt=system_prompt,
                result=result,
                trace_context=trace_context,
                call_type="generate",
            )
            return result
        except Exception as e:
            retry_max_tokens = self._infer_retry_max_tokens(str(e))
            if retry_max_tokens is not None:
                try:
                    print(
                        f"Retrying with reduced max_tokens={retry_max_tokens} "
                        f"(requested={requested_max_tokens})"
                    )
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        max_tokens=retry_max_tokens,
                        temperature=temperature
                    )
                    content = response.choices[0].message.content or ""
                    result = {
                        "content": content,
                        "finish_reason": response.choices[0].finish_reason,
                        "requested_max_tokens": requested_max_tokens,
                        "used_max_tokens": retry_max_tokens,
                        "retried": True,
                        "error": None
                    }
                    self._notify_request_observer(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        result=result,
                        trace_context=trace_context,
                        call_type="generate",
                    )
                    return result
                except Exception as retry_error:
                    print(f"Error calling model server after retry: {retry_error}")
                    result = {
                        "content": "",
                        "finish_reason": "error",
                        "requested_max_tokens": requested_max_tokens,
                        "used_max_tokens": retry_max_tokens,
                        "retried": True,
                        "error": str(retry_error)
                    }
                    self._notify_request_observer(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        result=result,
                        trace_context=trace_context,
                        call_type="generate",
                    )
                    return result
            print(f"Error calling model server: {e}")
            result = {
                "content": "",
                "finish_reason": "error",
                "requested_max_tokens": requested_max_tokens,
                "used_max_tokens": requested_max_tokens,
                "retried": False,
                "error": str(e)
            }
            self._notify_request_observer(
                prompt=prompt,
                system_prompt=system_prompt,
                result=result,
                trace_context=trace_context,
                call_type="generate",
            )
            return result

    def _infer_retry_max_tokens(self, error_text: str) -> Optional[int]:
        """Infer a safe completion budget from context-length errors."""
        lowered = error_text.lower()
        if "maximum context length" not in lowered and "max_tokens" not in lowered:
            return None

        # vLLM-style message: "(16384 > 4096 - 101)"
        expr_match = re.search(r"\((\d+)\s*>\s*(\d+)\s*-\s*(\d+)\)", error_text)
        if expr_match:
            model_limit = int(expr_match.group(2))
            input_tokens = int(expr_match.group(3))
            # Leave a little headroom to avoid edge-case off-by-small errors.
            return max(16, model_limit - input_tokens - 16)

        # OpenAI-style message: "...requested X tokens (A in messages, B in completion)"
        req_match = re.search(r"\((\d+)\s+in messages,\s*(\d+)\s+in completion\)", lowered)
        max_ctx_match = re.search(r"maximum context length is (\d+)", lowered)
        if req_match and max_ctx_match:
            input_tokens = int(req_match.group(1))
            model_limit = int(max_ctx_match.group(1))
            return max(16, model_limit - input_tokens - 16)

        # Fallback conservative retry.
        return 512
    
    def solve_math_problem(self, question: str, retrieved_memories: str = "",
                           trace_context: Optional[Dict[str, Any]] = None) -> Dict:
        """Solve a math problem with optional memory context"""
        
        # Base system prompt with anti-copying enforcement
        system_prompt = """You are a math problem solver. Solve problems step-by-step using clear reasoning.

Format your response as:
REASONING: <show your step-by-step calculations>
ANSWER: <final numeric answer only>"""
        
        # Add memory context if provided, with explicit warnings
        if retrieved_memories:
            system_prompt += f"\n\n{retrieved_memories}"
            system_prompt += "\n**Remember**: The hints above provide STRATEGIES ONLY. You must calculate the answer yourself using your own arithmetic."
        
        prompt = f"## Problem:\n{question}\n\n## Your Solution:"
        
        response_data = self.generate_with_metadata(
            prompt,
            system_prompt,
            max_tokens=self.solve_max_tokens,
            temperature=0.0,
            trace_context={**(trace_context or {}), "call_type": "solve_math_problem"},
        )
        response = response_data["content"]
        
        # Parse response
        reasoning = ""
        answer = ""
        
        if "REASONING:" in response and "ANSWER:" in response:
            parts = response.split("ANSWER:")
            reasoning = parts[0].replace("REASONING:", "").strip()
            answer = parts[1].strip()
        else:
            reasoning = response
            # Try to extract last number
            import re
            numbers = re.findall(r'-?\d+\.?\d*', response)
            answer = numbers[-1] if numbers else ""
        
        return {
            'reasoning': reasoning,
            'answer': answer,
            'full_response': response,
            'finish_reason': response_data.get('finish_reason'),
            'response_truncated': response_data.get('finish_reason') == 'length',
            'requested_max_tokens': response_data.get('requested_max_tokens'),
            'used_max_tokens': response_data.get('used_max_tokens'),
            'retried': response_data.get('retried', False),
            'response_error': response_data.get('error')
        }

    def self_reflect_trajectory_success(
        self,
        question: str,
        full_response: str,
        trace_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Have the model self-assess whether its own trajectory solved the problem correctly."""
        system_prompt = (
            "You are grading whether a proposed solution likely solved a math problem correctly. "
            "You must decide using only the question and proposed solution."
        )
        prompt = (
            "Decide if the proposed solution is likely correct.\n\n"
            "Return exactly:\n"
            "JUDGMENT: SUCCESS or FAILURE\n"
            "CONFIDENCE: <0-100 integer>\n"
            "REASON: <one short sentence>\n\n"
            f"## Problem:\n{question}\n\n"
            f"## Proposed Solution:\n{full_response}\n"
        )
        result = self.generate_with_metadata(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=self.self_reflect_max_tokens,
            temperature=0.0,
            trace_context={**(trace_context or {}), "call_type": "self_reflect_success"},
        )
        text = result.get("content", "") or ""
        parse_failed = False
        parse_failure_reason = ""
        judgment = False

        if result.get("error") or result.get("finish_reason") == "error":
            parse_failed = True
            parse_failure_reason = "response_error"
        elif not text.strip():
            parse_failed = True
            parse_failure_reason = "empty_response"
        else:
            parsed_judgment = self._parse_self_reflect_judgment(text)
            if parsed_judgment is None:
                parse_failed = True
                parse_failure_reason = "malformed_judgment"
            else:
                judgment = parsed_judgment

        confidence = self._parse_self_reflect_confidence(text)
        return {
            "success": judgment,
            "parse_failed": parse_failed,
            "parse_failure_reason": parse_failure_reason,
            "confidence": confidence,
            "raw_response": text,
            "finish_reason": result.get("finish_reason"),
            "response_truncated": result.get("finish_reason") == "length",
            "requested_max_tokens": result.get("requested_max_tokens"),
            "used_max_tokens": result.get("used_max_tokens"),
            "retried": result.get("retried", False),
            "response_error": result.get("error"),
        }

    def _parse_self_reflect_judgment(self, text: str) -> Optional[bool]:
        """Parse SUCCESS/FAILURE from explicit JUDGMENT field only."""
        upper = text.upper()
        match = re.search(r"JUDGMENT\s*:\s*(SUCCESS|FAILURE)", upper)
        if not match:
            return None
        return match.group(1) == "SUCCESS"

    def _parse_self_reflect_confidence(self, text: str) -> Optional[int]:
        """Parse confidence as integer [0, 100] when present."""
        match = re.search(r"CONFIDENCE\s*:\s*(\d{1,3})", text.upper())
        if not match:
            return None
        value = int(match.group(1))
        return max(0, min(100, value))

    def _notify_request_observer(
        self,
        prompt: str,
        system_prompt: Optional[str],
        result: Dict[str, Any],
        trace_context: Optional[Dict[str, Any]],
        call_type: str,
    ):
        if self.request_observer is None:
            return

        event = {
            "model_name": self.model_name,
            "call_type": (trace_context or {}).get("call_type", call_type),
            "prompt": prompt,
            "system_prompt": system_prompt,
            "response_text": result.get("content", ""),
            "response_length_chars": len(result.get("content", "") or ""),
            "response_length_words": len((result.get("content", "") or "").split()),
            "finish_reason": result.get("finish_reason"),
            "requested_max_tokens": result.get("requested_max_tokens"),
            "used_max_tokens": result.get("used_max_tokens"),
            "retried": result.get("retried", False),
            "response_error": result.get("error"),
        }
        if trace_context:
            event.update(trace_context)
        try:
            self.request_observer(event)
        except Exception as observer_error:
            print(f"[llm_client] request observer failed: {observer_error}")

class JudgeClient(LlamaServerClient):
    """Separate client for judge model (typically larger/faster model on different port)"""
    
    def __init__(self, base_url="http://localhost:8081/v1", model_name="qwen3-4b"):
        super().__init__(base_url=base_url, model_name=model_name)
