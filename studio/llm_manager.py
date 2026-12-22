"""Exclusive GPU lifecycle manager for Strata (Qwen4-35B-A3B-Unbound)."""
from __future__ import annotations

import json
import re
import subprocess
import time
from typing import Any, Callable

import httpx
from openai import OpenAI

from .config import STRATA_BASE_URL, STRATA_BIN, STRATA_PRESET


class StrataManager:
    def __init__(self, log_fn: Callable[[str], None] | None = None):
        self.log = log_fn or (lambda msg: print(f"[Strata] {msg}", flush=True))
        self.base_url = STRATA_BASE_URL
        self.model_id: str | None = None
        self._proc: subprocess.Popen | None = None

    def is_ready(self, timeout: float = 3.0) -> str | None:
        try:
            r = httpx.get(f"{self.base_url}/models", timeout=timeout)
            if r.status_code == 200:
                data = r.json().get("data", [])
                if data:
                    return data[0].get("id", "default")
                return "default"
        except Exception:
            return None
        return None

    def start(self, wait_timeout_sec: int = 240) -> str:
        mid = self.is_ready()
        if mid:
            self.model_id = mid
            self.log(f"Strata already running: {mid}")
            return mid

        cmd = [
            STRATA_BIN,
            "launch",
            "--preset",
            STRATA_PRESET,
            "--thinking",
            "off",
            "--set",
            "STRATA_PREFILL_CPU_SHARE=0",
            "--no-tui",
            "--yes",
        ]
        self.log(f"Starting Strata preset '{STRATA_PRESET}'...")
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=wait_timeout_sec,
        )
        if res.returncode != 0:
            tail = (res.stdout or "")[-1200:]
            raise RuntimeError(f"Strata launch failed (exit {res.returncode}):\n{tail}")

        t0 = time.time()
        while time.time() - t0 < 60:
            mid = self.is_ready()
            if mid:
                self.model_id = mid
                self.log(f"Strata ready: {mid}")
                return mid
            time.sleep(1.5)

        raise RuntimeError("Strata launched but /v1/models did not respond in time.")

    def stop(self) -> None:
        self.log("Stopping Strata to release GPU VRAM...")
        for args in (
            [STRATA_BIN, "launch", "--stop", "--preset", STRATA_PRESET],
            [STRATA_BIN, "launch", "--stop"],
        ):
            try:
                subprocess.run(
                    args,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
            except Exception:
                pass
        # Wait briefly for VRAM release
        for _ in range(10):
            if not self.is_ready(timeout=1.5):
                break
            time.sleep(1.0)
        time.sleep(2.0)
        self.model_id = None
        self.log("Strata stopped.")

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 3072,
        temperature: float = 0.1,
        retries: int = 1,
    ) -> str:
        if not self.model_id:
            self.model_id = self.is_ready() or "default"
        client = OpenAI(base_url=self.base_url, api_key="local", timeout=180.0)
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature if attempt == 0 else min(0.3, temperature + 0.1),
                    max_tokens=max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                raw = resp.choices[0].message.content or ""
                return re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
            except Exception as e:
                last_err = e
                self.log(f"LLM text retry {attempt + 1}/{retries}: {e}")
        raise RuntimeError(f"LLM text failed after {retries + 1} attempts: {last_err}")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        temperature: float = 0.1,
        retries: int = 2,
    ) -> Any:
        if not self.model_id:
            self.model_id = self.is_ready() or "default"
        client = OpenAI(base_url=self.base_url, api_key="local", timeout=180.0)
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature if attempt == 0 else min(0.3, temperature + 0.1),
                    max_tokens=max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                raw = resp.choices[0].message.content or ""
                return _extract_json(raw)
            except Exception as e:
                last_err = e
                self.log(f"LLM JSON parse retry {attempt + 1}/{retries}: {e}")
        raise RuntimeError(f"LLM JSON failed after {retries + 1} attempts: {last_err}")


def _extract_json(raw: str) -> Any:
    s = raw.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Try locating outermost JSON object or array
        start_obj = s.find("{")
        end_obj = s.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            return json.loads(s[start_obj : end_obj + 1])
        start_arr = s.find("[")
        end_arr = s.rfind("]")
        if start_arr != -1 and end_arr > start_arr:
            return json.loads(s[start_arr : end_arr + 1])
        raise
