
"""
Unified API client for all agents.
Supports:
- Chat Completions API (client.chat.completions.create)
- Responses API (client.responses.create)
- Streaming
- Model-specific Thinking/Reasoning modes
- Verbose debugging
"""

import os
import json
import time
import threading
from typing import Optional, Dict, Any, List, Union

from config import (
    USE_OPENAI_SDK,
    NVIDIA_API_KEY,
    BASE_URL,
    INVOKE_URL,
    RESPONSES_URL,
    STREAM,
    THINKING,
    THINKING_EXTRA_BODY,
    THINKING_REASONING_FIELD,
    API_TYPE,
    API_TYPE_FALLBACK,
    MODEL_NAME,
    MAX_TOKENS,
    TEMPERATURE,
    TOP_P,
    FREQUENCY_PENALTY,
    PRESENCE_PENALTY,
    LOG_RESPONSES,
    LOG_DIR,
    ACTIVE_PROFILE,

)

# Import verbose utilities
from utils_verbose import debug, debug_input, debug_output, is_verbose

from utils import get_retry_session

if USE_OPENAI_SDK:
    from openai import OpenAI


class APIClient:
    """
    Unified API client supporting both Chat Completions and Responses API.
    Automatically handles model-specific thinking/reasoning modes.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._api_calls = 0
        self._reasoning_chars = 0

        if USE_OPENAI_SDK:
            self.client = OpenAI(base_url=BASE_URL, api_key=NVIDIA_API_KEY)
            self._mode = "OpenAI SDK"
        else:
            self.client = None
            self.headers = {
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Accept": ("text/event-stream" if STREAM else "application/json"),
                "Content-Type": "application/json",
            }
            self._mode = "Raw requests"

        self.session = get_retry_session()

        if LOG_RESPONSES:
            os.makedirs(LOG_DIR, exist_ok=True)

        self._log(f"  API Mode   : {self._mode}")
        self._log(f"  API Type   : {API_TYPE.upper()}")
        self._log(f"  Model      : {MODEL_NAME}")
        self._log(f"  Profile    : {ACTIVE_PROFILE}")
        self._log(f"  Streaming  : {'ON' if STREAM else 'OFF'}")
        self._log(f"  Thinking   : {'ON' if THINKING else 'OFF'}")

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    @property
    def api_calls(self) -> int:
        return self._api_calls

    @property
    def reasoning_chars(self) -> int:
        return self._reasoning_chars

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  MAIN ENTRY POINT
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def call(
        self,
        prompt: str,
        system: str = None,
        temperature: Optional[float] = None,
        log_label: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        api_type: Optional[str] = None,
    ) -> Optional[str]:
        """
        Make an API call using the appropriate API type.

        Args:
            prompt: User prompt (or full input for Responses API)
            system: System instruction (used in Chat API, prepended in Responses API)
            temperature: Override temperature
            log_label: Label for logging file
            extra_body: Override extra_body for thinking config
            api_type: Override API type ("chat" or "responses")

        Returns:
            Response content or None on failure
        """
        v = self.verbose or is_verbose()
        thread_id = str(threading.current_thread().ident)[-4:]
        print(f"[Thread {thread_id}] request send", flush=True)
        
        if v:
            prompt_preview = prompt[:100] + "..." if len(prompt) > 100 else prompt
            debug(f"APIClient.call: api_call #{self._api_calls + 1}, type={api_type or API_TYPE}, temp={temperature or TEMPERATURE}, prompt_len={len(prompt)}")
        
        self._api_calls += 1
        temp = temperature if temperature is not None else TEMPERATURE
        final_api_type = api_type or API_TYPE
        final_extra_body = extra_body if extra_body is not None else THINKING_EXTRA_BODY

        # Route to appropriate API
        if final_api_type == "responses":
            content = self._call_responses_api(prompt, system, temp, final_extra_body)
        else:
            content = self._call_chat_api(prompt, system, temp, final_extra_body)

        # Try fallback if primary fails
        if content is None and API_TYPE_FALLBACK:
            self._log(f" ⟳ Trying fallback API: {API_TYPE_FALLBACK}")
            print(f"[Thread {thread_id}] request send (fallback)", flush=True)
            if v:
                debug(f"APIClient.call: primary API failed, trying fallback: {API_TYPE_FALLBACK}")
            if API_TYPE_FALLBACK == "responses":
                content = self._call_responses_api(prompt, system, temp, final_extra_body)
            else:
                content = self._call_chat_api(prompt, system, temp, final_extra_body)

        # Log response
        if LOG_RESPONSES and content and log_label:
            log_path = os.path.join(LOG_DIR, f"{log_label}.txt")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(content)
        
        if v:
            if content:
                content_preview = content[:100] + "..." if len(content) > 100 else content
                debug(f"APIClient.call: success, response_len={len(content)}")
            else:
                debug(f"APIClient.call: FAILED (returned None)")

        return content

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  CHAT COMPLETIONS API
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _call_chat_api(
        self,
        prompt: str,
        system: str,
        temp: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Call using Chat Completions API."""
        if USE_OPENAI_SDK:
            return self._call_chat_sdk(prompt, system, temp, extra_body)
        else:
            return self._call_chat_raw(prompt, system, temp, extra_body)

    def _call_chat_sdk(
        self,
        prompt: str,
        system: str,
        temp: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Chat Completions API via OpenAI SDK."""
        try:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            kwargs = {
                "model": MODEL_NAME,
                "messages": messages,
                "temperature": temp,
                "top_p": TOP_P,
                "max_tokens": MAX_TOKENS,
                "stream": STREAM,
            }

            if extra_body:
                kwargs["extra_body"] = extra_body

            completion = self.client.chat.completions.create(**kwargs)
            thread_id = str(threading.current_thread().ident)[-4:]
            print(f"[Thread {thread_id}] req accept", flush=True)

            if STREAM:
                return self._handle_chat_stream_sdk(completion)
            else:
                content = completion.choices[0].message.content
                
                reasoning = getattr(completion.choices[0].message, "reasoning_content", None)
                if reasoning:
                    print(f"[Thread {thread_id}] thinking", flush=True)
                    if self.verbose:
                        print(f"[Thread {thread_id}] [Thinking] {reasoning}", flush=True)
                        
                print(f"[Thread {thread_id}] generating", flush=True)
                if self.verbose and content:
                    print(f"[Thread {thread_id}] [Generating] {content}", flush=True)
                    
                self._log_usage(completion)
                return content

        except Exception as e:
            self._log(f"        ✗ Chat API: {e}")
            return None

    def _handle_chat_stream_sdk(self, completion) -> str:
        """Handle streaming from Chat Completions API (SDK)."""
        thread_id = str(threading.current_thread().ident)[-4:]
        content_chunks = []
        reasoning_chunks = []
        
        has_printed_thinking = False
        has_printed_generating = False
        
        thinking_buffer = ""
        generating_buffer = ""

        for chunk in completion:
            if not getattr(chunk, "choices", None):
                if hasattr(chunk, "usage") and chunk.usage:
                    self._log_usage_obj(chunk.usage)
                continue

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            # Filter reasoning content (various field names)
            reasoning_chunk = None
            if THINKING:
                for field in ["reasoning_content", "thinking_content", "reasoning"]:
                    reasoning = getattr(delta, field, None)
                    if reasoning:
                        reasoning_chunk = reasoning
                        break

            if reasoning_chunk:
                if not has_printed_thinking:
                    print(f"[Thread {thread_id}] thinking", flush=True)
                    has_printed_thinking = True
                
                reasoning_chunks.append(reasoning_chunk)
                
                if self.verbose:
                    thinking_buffer += reasoning_chunk
                    if "\n" in thinking_buffer:
                        lines = thinking_buffer.split("\n")
                        for line in lines[:-1]:
                            print(f"[Thread {thread_id}] [Thinking] {line}", flush=True)
                        thinking_buffer = lines[-1]

            if delta.content is not None:
                if not has_printed_generating:
                    print(f"[Thread {thread_id}] generating", flush=True)
                    has_printed_generating = True
                
                content_chunks.append(delta.content)
                
                if self.verbose:
                    generating_buffer += delta.content
                    if "\n" in generating_buffer:
                        lines = generating_buffer.split("\n")
                        for line in lines[:-1]:
                            print(f"[Thread {thread_id}] [Generating] {line}", flush=True)
                        generating_buffer = lines[-1]

        if self.verbose:
            if thinking_buffer:
                print(f"[Thread {thread_id}] [Thinking] {thinking_buffer}", flush=True)
            if generating_buffer:
                print(f"[Thread {thread_id}] [Generating] {generating_buffer}", flush=True)

        content = "".join(content_chunks)
        self._log_reasoning(reasoning_chunks)

        return content

    def _call_chat_raw(
        self,
        prompt: str,
        system: str,
        temp: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Chat Completions API via raw requests."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "temperature": temp,
            "top_p": TOP_P,
            "frequency_penalty": FREQUENCY_PENALTY,
            "presence_penalty": PRESENCE_PENALTY,
            "stream": STREAM,
        }

        if extra_body:
            for key, value in extra_body.items():
                payload[key] = value

        try:
            r = self.session.post(INVOKE_URL, headers=self.headers, json=payload, timeout=600)

            if r.status_code != 200:
                self._log(f"        ✗ HTTP {r.status_code}: {r.text[:200]}")
                return None

            thread_id = str(threading.current_thread().ident)[-4:]
            print(f"[Thread {thread_id}] req accept", flush=True)

            if STREAM:
                return self._handle_chat_stream_raw(r)
            else:
                data = r.json()
                choice = data.get("choices", [{}])[0]
                message = choice.get("message", {})
                content = message.get("content", "")
                reasoning = message.get("reasoning_content", message.get("thinking_content", message.get("reasoning", None)))
                
                if reasoning:
                    print(f"[Thread {thread_id}] thinking", flush=True)
                    if self.verbose:
                        print(f"[Thread {thread_id}] [Thinking] {reasoning}", flush=True)
                        
                print(f"[Thread {thread_id}] generating", flush=True)
                if self.verbose and content:
                    print(f"[Thread {thread_id}] [Generating] {content}", flush=True)
                    
                self._log_usage_dict(data.get("usage", {}))
                return content

        except Exception as e:
            self._log(f"        ✗ Chat API: {e}")
            return None

    def _handle_chat_stream_raw(self, response) -> str:
        """Handle streaming from Chat Completions API (raw)."""
        thread_id = str(threading.current_thread().ident)[-4:]
        content_chunks = []
        reasoning_chunks = []
        
        has_printed_thinking = False
        has_printed_generating = False
        
        thinking_buffer = ""
        generating_buffer = ""

        for line in response.iter_lines():
            if not line:
                continue
            d = line.decode("utf-8")
            if d.startswith("data: "):
                d = d[6:]
            if d.strip() == "[DONE]":
                break
            try:
                obj = json.loads(d)
                choices = obj.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                # Filter reasoning
                reasoning_chunk = None
                if THINKING:
                    for field in ["reasoning_content", "thinking_content", "reasoning"]:
                        if field in delta:
                            reasoning_chunk = delta[field]
                            break

                if reasoning_chunk:
                    if not has_printed_thinking:
                        print(f"[Thread {thread_id}] thinking", flush=True)
                        has_printed_thinking = True
                    
                    reasoning_chunks.append(reasoning_chunk)
                    
                    if self.verbose:
                        thinking_buffer += reasoning_chunk
                        if "\n" in thinking_buffer:
                            lines = thinking_buffer.split("\n")
                            for line in lines[:-1]:
                                print(f"[Thread {thread_id}] [Thinking] {line}", flush=True)
                            thinking_buffer = lines[-1]

                content = delta.get("content")
                if content:
                    if not has_printed_generating:
                        print(f"[Thread {thread_id}] generating", flush=True)
                        has_printed_generating = True
                    
                    content_chunks.append(content)
                    
                    if self.verbose:
                        generating_buffer += content
                        if "\n" in generating_buffer:
                            lines = generating_buffer.split("\n")
                            for line in lines[:-1]:
                                print(f"[Thread {thread_id}] [Generating] {line}", flush=True)
                            generating_buffer = lines[-1]
            except json.JSONDecodeError:
                continue

        if self.verbose:
            if thinking_buffer:
                print(f"[Thread {thread_id}] [Thinking] {thinking_buffer}", flush=True)
            if generating_buffer:
                print(f"[Thread {thread_id}] [Generating] {generating_buffer}", flush=True)

        self._log_reasoning(reasoning_chunks)
        return "".join(content_chunks)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  RESPONSES API
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _call_responses_api(
        self,
        prompt: str,
        system: str,
        temp: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Call using Responses API."""
        if USE_OPENAI_SDK:
            return self._call_responses_sdk(prompt, system, temp, extra_body)
        else:
            return self._call_responses_raw(prompt, system, temp, extra_body)

    def _call_responses_sdk(
        self,
        prompt: str,
        system: str,
        temp: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Responses API via OpenAI SDK."""
        try:
            # Combine system + prompt for Responses API
            full_input = prompt
            if system:
                full_input = f"{system}\n\n{prompt}"

            kwargs = {
                "model": MODEL_NAME,
                "input": full_input,
                "max_output_tokens": MAX_TOKENS,
                "temperature": temp,
                "top_p": TOP_P,
                "stream": STREAM,
            }

            if extra_body:
                kwargs.update(extra_body)

            response = self.client.responses.create(**kwargs)
            thread_id = str(threading.current_thread().ident)[-4:]
            print(f"[Thread {thread_id}] req accept", flush=True)

            if STREAM:
                return self._handle_responses_stream_sdk(response)
            else:
                content = self._extract_responses_content(response)
                
                reasoning = getattr(response, "reasoning_text", getattr(response, "reasoning", None))
                if reasoning:
                    print(f"[Thread {thread_id}] thinking", flush=True)
                    if self.verbose:
                        print(f"[Thread {thread_id}] [Thinking] {reasoning}", flush=True)
                        
                print(f"[Thread {thread_id}] generating", flush=True)
                if self.verbose and content:
                    print(f"[Thread {thread_id}] [Generating] {content}", flush=True)
                return content

        except Exception as e:
            self._log(f"        ✗ Responses API: {e}")
            return None

    def _handle_responses_stream_sdk(self, response) -> str:
        """Handle streaming from Responses API (SDK)."""
        thread_id = str(threading.current_thread().ident)[-4:]
        content_chunks = []
        reasoning_chunks = []
        reasoning_done = False
        
        has_printed_thinking = False
        has_printed_generating = False
        
        thinking_buffer = ""
        generating_buffer = ""

        for chunk in response:
            chunk_type = getattr(chunk, "type", None)
            delta = getattr(chunk, "delta", "")

            # Handle reasoning/thinking chunks
            if chunk_type == "response.reasoning_text.delta":
                if delta:
                    if not has_printed_thinking:
                        print(f"[Thread {thread_id}] thinking", flush=True)
                        has_printed_thinking = True
                    reasoning_chunks.append(delta)
                    if self.verbose:
                        thinking_buffer += delta
                        if "\n" in thinking_buffer:
                            lines = thinking_buffer.split("\n")
                            for line in lines[:-1]:
                                print(f"[Thread {thread_id}] [Thinking] {line}", flush=True)
                            thinking_buffer = lines[-1]

            # Handle output text chunks
            elif chunk_type == "response.output_text.delta":
                if not reasoning_done and reasoning_chunks:
                    reasoning_done = True
                if delta:
                    if not has_printed_generating:
                        print(f"[Thread {thread_id}] generating", flush=True)
                        has_printed_generating = True
                    content_chunks.append(delta)
                    if self.verbose:
                        generating_buffer += delta
                        if "\n" in generating_buffer:
                            lines = generating_buffer.split("\n")
                            for line in lines[:-1]:
                                print(f"[Thread {thread_id}] [Generating] {line}", flush=True)
                            generating_buffer = lines[-1]

            # Handle other delta types (some models use different names)
            elif chunk_type and "delta" in chunk_type:
                if "reasoning" in chunk_type.lower() or "thinking" in chunk_type.lower():
                    if delta:
                        if not has_printed_thinking:
                            print(f"[Thread {thread_id}] thinking", flush=True)
                            has_printed_thinking = True
                        reasoning_chunks.append(delta)
                        if self.verbose:
                            thinking_buffer += delta
                            if "\n" in thinking_buffer:
                                lines = thinking_buffer.split("\n")
                                for line in lines[:-1]:
                                    print(f"[Thread {thread_id}] [Thinking] {line}", flush=True)
                                thinking_buffer = lines[-1]
                elif "output" in chunk_type.lower() or "text" in chunk_type.lower():
                    if delta:
                        if not has_printed_generating:
                            print(f"[Thread {thread_id}] generating", flush=True)
                            has_printed_generating = True
                        content_chunks.append(delta)
                        if self.verbose:
                            generating_buffer += delta
                            if "\n" in generating_buffer:
                                lines = generating_buffer.split("\n")
                                for line in lines[:-1]:
                                    print(f"[Thread {thread_id}] [Generating] {line}", flush=True)
                                generating_buffer = lines[-1]

        if self.verbose:
            if thinking_buffer:
                print(f"[Thread {thread_id}] [Thinking] {thinking_buffer}", flush=True)
            if generating_buffer:
                print(f"[Thread {thread_id}] [Generating] {generating_buffer}", flush=True)

        content = "".join(content_chunks)
        self._log_reasoning(reasoning_chunks)

        return content

    def _extract_responses_content(self, response) -> str:
        """Extract content from non-streaming Responses API response."""
        # The response structure may vary - try common patterns
        if hasattr(response, "output_text"):
            return response.output_text
        if hasattr(response, "output"):
            if isinstance(response.output, str):
                return response.output
            if hasattr(response, "text"):
                return response.text
        if hasattr(response, "content"):
            return response.content

        # Try to get from choices-like structure
        if hasattr(response, "choices") and response.choices:
            choice = response.choices[0]
            if hasattr(choice, "text"):
                return choice.text
            if hasattr(choice, "message") and hasattr(choice.message, "content"):
                return choice.message.content

        self._log(f"        ⚠ Unknown response structure: {type(response)}")
        return str(response)

    def _call_responses_raw(
        self,
        prompt: str,
        system: str,
        temp: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Responses API via raw requests."""
        full_input = prompt
        if system:
            full_input = f"{system}\n\n{prompt}"

        payload = {
            "model": MODEL_NAME,
            "input": full_input,
            "max_output_tokens": MAX_TOKENS,
            "temperature": temp,
            "top_p": TOP_P,
            "stream": STREAM,
        }

        if extra_body:
            payload.update(extra_body)

        try:
            r = self.session.post(RESPONSES_URL, headers=self.headers, json=payload, timeout=600)

            if r.status_code != 200:
                self._log(f"        ✗ HTTP {r.status_code}: {r.text[:200]}")
                return None

            thread_id = str(threading.current_thread().ident)[-4:]
            print(f"[Thread {thread_id}] req accept", flush=True)

            if STREAM:
                return self._handle_responses_stream_raw(r)
            else:
                data = r.json()
                content = data.get("output_text", data.get("output", data.get("text", "")))
                reasoning = data.get("reasoning_text", data.get("reasoning", ""))
                
                if reasoning:
                    print(f"[Thread {thread_id}] thinking", flush=True)
                    if self.verbose:
                        print(f"[Thread {thread_id}] [Thinking] {reasoning}", flush=True)
                        
                print(f"[Thread {thread_id}] generating", flush=True)
                if self.verbose and content:
                    print(f"[Thread {thread_id}] [Generating] {content}", flush=True)
                return content

        except Exception as e:
            self._log(f"        ✗ Responses API: {e}")
            return None

    def _handle_responses_stream_raw(self, response) -> str:
        """Handle streaming from Responses API (raw)."""
        thread_id = str(threading.current_thread().ident)[-4:]
        content_chunks = []
        reasoning_chunks = []
        
        has_printed_thinking = False
        has_printed_generating = False
        
        thinking_buffer = ""
        generating_buffer = ""

        for line in response.iter_lines():
            if not line:
                continue
            d = line.decode("utf-8")
            if d.startswith("data: "):
                d = d[6:]
            if d.strip() == "[DONE]":
                break
            try:
                obj = json.loads(d)
                chunk_type = obj.get("type", "")
                delta = obj.get("delta", "")

                if "reasoning" in chunk_type.lower() or "thinking" in chunk_type.lower():
                    if delta:
                        if not has_printed_thinking:
                            print(f"[Thread {thread_id}] thinking", flush=True)
                            has_printed_thinking = True
                        reasoning_chunks.append(delta)
                        if self.verbose:
                            thinking_buffer += delta
                            if "\n" in thinking_buffer:
                                lines = thinking_buffer.split("\n")
                                for line in lines[:-1]:
                                    print(f"[Thread {thread_id}] [Thinking] {line}", flush=True)
                                thinking_buffer = lines[-1]
                elif "output" in chunk_type.lower() or "text" in chunk_type.lower():
                    if delta:
                        if not has_printed_generating:
                            print(f"[Thread {thread_id}] generating", flush=True)
                            has_printed_generating = True
                        content_chunks.append(delta)
                        if self.verbose:
                            generating_buffer += delta
                            if "\n" in generating_buffer:
                                lines = generating_buffer.split("\n")
                                for line in lines[:-1]:
                                    print(f"[Thread {thread_id}] [Generating] {line}", flush=True)
                                generating_buffer = lines[-1]

            except json.JSONDecodeError:
                continue

        if self.verbose:
            if thinking_buffer:
                print(f"[Thread {thread_id}] [Thinking] {thinking_buffer}", flush=True)
            if generating_buffer:
                print(f"[Thread {thread_id}] [Generating] {generating_buffer}", flush=True)

        self._log_reasoning(reasoning_chunks)
        return "".join(content_chunks)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  LOGGING HELPERS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _log_usage(self, completion):
        """Log token usage from completion object."""
        if hasattr(completion, "usage") and completion.usage:
            self._log_usage_obj(completion.usage)

    def _log_usage_obj(self, usage):
        """Log token usage from usage object."""
        p = getattr(usage, "prompt_tokens", 0)
        c = getattr(usage, "completion_tokens", 0)
        t = getattr(usage, "total_tokens", p + c)
        self._log(f"        Tokens: p={p} c={c} t={t}")

    def _log_usage_dict(self, usage: dict):
        """Log token usage from usage dict."""
        if usage:
            self._log(f"        Tokens: p={usage.get('prompt_tokens','?')} c={usage.get('completion_tokens','?')} t={usage.get('total_tokens','?')}")

    def _log_reasoning(self, reasoning_chunks: List[str]):
        """Log reasoning/thinking content."""
        if reasoning_chunks:
            reasoning_text = "".join(reasoning_chunks)
            self._reasoning_chars += len(reasoning_text)
            self._log(f"        Thinking: {len(reasoning_text)} chars (discarded)")

            # Optionally save to file
            if LOG_RESPONSES:
                log_path = os.path.join(LOG_DIR, f"reasoning_{self._api_calls}.txt")
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write(reasoning_text)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  CONVENIENCE METHODS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def call_chat(
        self,
        prompt: str,
        system: str = None,
        temperature: Optional[float] = None,
        log_label: Optional[str] = None,
    ) -> Optional[str]:
        """Explicitly call Chat Completions API."""
        return self.call(prompt, system, temperature, log_label, api_type="chat")

    def call_responses(
        self,
        prompt: str,
        system: str = None,
        temperature: Optional[float] = None,
        log_label: Optional[str] = None,
    ) -> Optional[str]:
        """Explicitly call Responses API."""
        return self.call(prompt, system, temperature, log_label, api_type="responses")

    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            "api_calls": self._api_calls,
            "reasoning_chars_discarded": self._reasoning_chars,
            "api_type": API_TYPE,
            "model": MODEL_NAME,
        }
