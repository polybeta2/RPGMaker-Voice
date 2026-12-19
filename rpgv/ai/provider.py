"""Unified LLM/VLM provider configuration (.env) and async httpx client (OpenAI-compat & Gemini)."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from rpgv.config import ROOT_DIR

ProviderType = Literal["openai_compat", "gemini"]

DEFAULT_ENV_PATH = ROOT_DIR / ".env"

_ENV_KEYS = (
    "RPGV_LLM_PROVIDER",
    "RPGV_LLM_BASE_URL",
    "RPGV_LLM_API_KEY",
    "RPGV_LLM_MODEL",
    "RPGV_LLM_VISION",
    "RPGV_LLM_DISABLE_THINKING",
    "RPGV_LLM_JSON_MODE",
    "RPGV_LLM_PROXY",
)

_RE_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


class LLMConfig(BaseModel):
    provider: ProviderType = "openai_compat"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    vision: bool = True
    disable_thinking: bool = False
    json_mode: bool = False
    proxy: str = ""


def _parse_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def load_llm_config(env_path: Path = DEFAULT_ENV_PATH) -> LLMConfig:
    file_vals = _parse_env_file(env_path)

    def _get(key: str, default: str = "") -> str:
        return (file_vals.get(key) or os.environ.get(key) or default).strip()

    raw_provider = _get("RPGV_LLM_PROVIDER", "openai_compat").lower()
    provider: ProviderType = "gemini" if raw_provider == "gemini" else "openai_compat"
    default_url = (
        "https://generativelanguage.googleapis.com/v1beta"
        if provider == "gemini"
        else "https://api.openai.com/v1"
    )
    default_model = "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"
    vision_raw = _get("RPGV_LLM_VISION", "true").lower()
    no_think_raw = _get("RPGV_LLM_DISABLE_THINKING", "false").lower()
    json_mode_raw = _get("RPGV_LLM_JSON_MODE", "false").lower()
    return LLMConfig(
        provider=provider,
        base_url=_get("RPGV_LLM_BASE_URL", default_url),
        api_key=_get("RPGV_LLM_API_KEY", ""),
        model=_get("RPGV_LLM_MODEL", default_model),
        vision=vision_raw not in ("0", "false", "no", "off"),
        disable_thinking=no_think_raw in ("1", "true", "yes", "on"),
        json_mode=json_mode_raw in ("1", "true", "yes", "on"),
        proxy=_get("RPGV_LLM_PROXY", ""),
    )


def load_extra_llm_configs(env_path: Path = DEFAULT_ENV_PATH) -> list[tuple[LLMConfig, int]]:
    """Load optional auxiliary (LLMConfig, concurrency) endpoints from RPGV_LLM_EXTRA_ENDPOINTS JSON in .env."""
    file_vals = _parse_env_file(env_path)
    raw = (file_vals.get("RPGV_LLM_EXTRA_ENDPOINTS") or os.environ.get("RPGV_LLM_EXTRA_ENDPOINTS") or "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return []
    out: list[tuple[LLMConfig, int]] = []
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict) or not it.get("base_url") or not it.get("model"):
                continue
            conc = max(1, int(it.get("concurrency") or 4))
            cfg = LLMConfig(
                provider="gemini" if str(it.get("provider") or "").lower() == "gemini" else "openai_compat",
                base_url=str(it["base_url"]),
                api_key=str(it.get("api_key") or ""),
                model=str(it["model"]),
                vision=bool(it.get("vision", True)),
                disable_thinking=bool(it.get("disable_thinking", False)),
                json_mode=bool(it.get("json_mode", False)),
                proxy=str(it.get("proxy") or ""),
            )
            out.append((cfg, conc))
    return out


def save_llm_config(
    cfg: LLMConfig,
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    preserve_existing_key_if_empty: bool = True,
) -> dict[str, Any]:
    """Write LLM settings into .env while preserving unrelated keys (such as HF_TOKEN)."""
    existing = _parse_env_file(env_path)
    api_key = cfg.api_key.strip()
    if not api_key and preserve_existing_key_if_empty:
        api_key = existing.get("RPGV_LLM_API_KEY", "")

    updates = {
        "RPGV_LLM_PROVIDER": cfg.provider,
        "RPGV_LLM_BASE_URL": cfg.base_url.strip(),
        "RPGV_LLM_API_KEY": api_key,
        "RPGV_LLM_MODEL": cfg.model.strip(),
        "RPGV_LLM_VISION": "true" if cfg.vision else "false",
        "RPGV_LLM_DISABLE_THINKING": "true" if cfg.disable_thinking else "false",
        "RPGV_LLM_JSON_MODE": "true" if cfg.json_mode else "false",
        "RPGV_LLM_PROXY": cfg.proxy.strip(),
    }

    lines_out: list[str] = []
    seen: set[str] = set()
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = raw.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k = stripped.split("=", 1)[0].strip()
                if k in updates:
                    lines_out.append(f"{k}={updates[k]}")
                    seen.add(k)
                    continue
            lines_out.append(raw)

    for k in _ENV_KEYS:
        if k not in seen:
            lines_out.append(f"{k}={updates[k]}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines_out).rstrip("\n") + "\n", encoding="utf-8")
    return masked_llm_config(env_path=env_path)


def _mask_secret(secret: str) -> str:
    s = secret.strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def masked_llm_config(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, Any]:
    cfg = load_llm_config(env_path)
    return {
        "provider": cfg.provider,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "vision": cfg.vision,
        "has_api_key": bool(cfg.api_key),
        "api_key_preview": _mask_secret(cfg.api_key),
    }


def extract_json_object(text: str) -> Any:
    """Robustly parse JSON from raw response text, fenced ```json blocks, or embedded JSON objects/arrays."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty LLM response.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    for m in _RE_JSON_FENCE.finditer(raw):
        fenced = m.group(1).strip()
        if not fenced:
            continue
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            continue

    # Scan candidate '{' and '[' positions using JSONDecoder.raw_decode so prose braces don't break parsing
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch not in ("{", "["):
            continue
        try:
            obj, _ = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, (dict, list)):
            return obj

    raise ValueError(f"Could not parse JSON from LLM output (len={len(raw)}).")


def _sanitize_http_error(exc: httpx.HTTPStatusError) -> httpx.HTTPStatusError:
    """Strip URL query strings/credentials from HTTPStatusError while preserving status code & headers."""
    req = exc.request
    safe_url = httpx.URL(scheme=req.url.scheme, host=req.url.host, port=req.url.port, path=req.url.path)
    safe_req = httpx.Request(req.method, safe_url)
    return httpx.HTTPStatusError(
        f"HTTPStatusError({exc.response.status_code})",
        request=safe_req,
        response=exc.response,
    )


_GEMINI_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "MALFORMED_FUNCTION_CALL",
})


class LLMClient:
    """Async lightweight multimodal client supporting OpenAI-compatible and Gemini Native APIs."""

    def __init__(
        self,
        cfg: LLMConfig,
        *,
        timeout: float = 90.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(timeout, connect=20.0),
            "transport": transport,
        }
        if transport is None:
            proxy_url = (cfg.proxy or "").strip()
            if proxy_url:
                client_kwargs["proxy"] = proxy_url
                client_kwargs["trust_env"] = False
            else:
                client_kwargs["trust_env"] = False
        self._client = httpx.AsyncClient(**client_kwargs)
        self.usage_stats: dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
        }

    def get_usage_stats(self) -> dict[str, int]:
        return dict(self.usage_stats)

    def reset_usage_stats(self) -> None:
        for k in self.usage_stats:
            self.usage_stats[k] = 0

    def _record_usage(self, prompt_t: int, completion_t: int, total_t: int, cached_t: int = 0) -> None:
        self.usage_stats["calls"] += 1
        self.usage_stats["prompt_tokens"] += max(0, int(prompt_t))
        self.usage_stats["completion_tokens"] += max(0, int(completion_t))
        self.usage_stats["cached_tokens"] += max(0, int(cached_t))
        self.usage_stats["total_tokens"] += max(0, int(total_t or (prompt_t + completion_t)))

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    def _encode_image(self, path: Path) -> tuple[str, str] | None:
        if not path.exists() or not path.is_file():
            return None
        ext = path.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp" if ext == ".webp" else "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return mime, b64

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[Path] | None = None,
        temperature: float = 0.2,
    ) -> Any:
        imgs = image_paths if (self.cfg.vision and image_paths) else []
        if self.cfg.provider == "gemini":
            text = await self._call_gemini(system_prompt, user_prompt, imgs, temperature)
        else:
            text = await self._call_openai_compat(system_prompt, user_prompt, imgs, temperature)
        return extract_json_object(text)

    async def _call_openai_compat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[Path],
        temperature: float,
    ) -> str:
        base = self.cfg.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        user_content: Any
        if image_paths:
            parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for p in image_paths[:2]:
                enc = self._encode_image(p)
                if enc:
                    mime, b64 = enc
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    })
            user_content = parts
        else:
            user_content = user_prompt

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self.cfg.disable_thinking:
            payload["reasoning_effort"] = "none"
        if self.cfg.json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = await self._client.post(url, headers=headers, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise _sanitize_http_error(exc) from None
        data = resp.json()
        usage = data.get("usage")
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            pdet = usage.get("prompt_tokens_details") or {}
            cached = int(
                (pdet.get("cached_tokens") if isinstance(pdet, dict) else 0)
                or usage.get("prompt_cache_hit_tokens")
                or 0
            )
            self._record_usage(pt, ct, tt, cached)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return str(content or "")

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[Path],
        temperature: float,
    ) -> str:
        base = self.cfg.base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
        model = self.cfg.model.strip() or "gemini-2.5-flash"
        url = f"{base}/models/{model}:generateContent"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["x-goog-api-key"] = self.cfg.api_key

        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for p in image_paths[:2]:
            enc = self._encode_image(p)
            if enc:
                mime, b64 = enc
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        resp = await self._client.post(url, headers=headers, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise _sanitize_http_error(exc) from None
        data = resp.json()
        umeta = data.get("usageMetadata")
        if isinstance(umeta, dict):
            pt = int(umeta.get("promptTokenCount") or 0)
            ct = int(umeta.get("candidatesTokenCount") or 0)
            tt = int(umeta.get("totalTokenCount") or (pt + ct))
            cached = int(umeta.get("cachedContentTokenCount") or 0)
            self._record_usage(pt, ct, tt, cached)
        prompt_fb = data.get("promptFeedback")
        if isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
            raise RuntimeError(f"Gemini prompt blocked: {prompt_fb['blockReason']}")
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError("Gemini returned no candidates")
        cand0 = cands[0] if isinstance(cands[0], dict) else {}
        finish_reason = str(cand0.get("finishReason") or "").upper()
        out_parts = (cand0.get("content") or {}).get("parts") or []
        if finish_reason in _GEMINI_BLOCKED_FINISH_REASONS and not out_parts:
            raise RuntimeError(f"Gemini candidate blocked: {finish_reason}")
        text = "\n".join(str(pt.get("text", "")) for pt in out_parts if isinstance(pt, dict))
        if finish_reason in _GEMINI_BLOCKED_FINISH_REASONS and not text.strip():
            raise RuntimeError(f"Gemini candidate blocked: {finish_reason}")
        return text

    async def test_connection(self) -> dict[str, Any]:
        """Lightweight connectivity test verifying credentials and JSON output."""
        res = await self.complete_json(
            system_prompt="Reply strictly with JSON: {\"ok\": true, \"pong\": \"ready\"}",
            user_prompt="ping",
            temperature=0.0,
        )
        return {"ok": True, "provider": self.cfg.provider, "model": self.cfg.model, "echo": res}
