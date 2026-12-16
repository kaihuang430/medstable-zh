"""Async OpenAI-compatible SSE client for MedStable-ZH (with deterministic MEDEVAL_MOCK=1 offline mode).

Aligned with ../medeval-zh/src/medeval/clients.py:
- Reads API keys strictly from environment / .env (never logs secrets).
- Captures content, reasoning (reasoning_content), usage, model_returned, finish_reason, and latencies.
- Explicitly forwards temperature when set in config (e.g., extractor temperature=0.0).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
KEEP_HEADERS = (
    "x-request-id",
    "x-ds-trace-id",
    "x-dashscope-request-id",
    "x-tt-logid",
    "x-client-request-id",
    "request-id",
)


def load_dotenv_if_present(root: Path) -> None:
    env_path = root / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ and v:
            os.environ[k] = v


def mock_enabled() -> bool:
    return os.environ.get("MEDEVAL_MOCK", "").strip().lower() in ("1", "true", "yes")


def resolve_endpoint(cfg: dict, providers: dict) -> tuple[str, str]:
    prov = providers[cfg["vendor"]]
    base = os.environ.get(prov.get("base_url_env") or "", "").strip() or prov["base_url"]
    key = os.environ.get(prov.get("api_key_env") or "", "").strip()
    return base.rstrip("/"), key


@dataclass
class ChatResult:
    ok: bool = False
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    model_returned: str | None = None
    response_id: str | None = None
    headers: dict = field(default_factory=dict)
    latency_first_token_s: float | None = None
    latency_total_s: float | None = None
    attempts: int = 0
    error: str | None = None
    http_status: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _build_payload(cfg: dict, messages: list[dict]) -> dict:
    body: dict = {
        "model": cfg["model"],
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "temperature" in cfg and cfg["temperature"] is not None:
        body["temperature"] = float(cfg["temperature"])
    if cfg.get("max_tokens"):
        body["max_tokens"] = int(cfg["max_tokens"])
    for k, v in (cfg.get("extra_body") or {}).items():
        body[k] = v
    return body


async def _call_stream_once(
    client: httpx.AsyncClient,
    cfg: dict,
    providers: dict,
    messages: list[dict],
    timeout_s: int,
) -> ChatResult:
    base, key = resolve_endpoint(cfg, providers)
    prov = providers[cfg["vendor"]]
    if not key:
        return ChatResult(ok=False, http_status=0, error=f"Missing env var {prov.get('api_key_env')}")
    url = f"{base}/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = _build_payload(cfg, messages)
    res = ChatResult()
    t0 = time.perf_counter()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    try:
        async with client.stream("POST", url, headers=headers, json=body, timeout=timeout_s) as r:
            res.http_status = r.status_code
            res.headers = {k: v for k, v in r.headers.items() if k.lower() in KEEP_HEADERS}
            if r.status_code != 200:
                text = (await r.aread()).decode("utf-8", "replace")[:2000]
                res.error = f"HTTP {r.status_code}: {text}"
                return res
            async for line in r.aiter_lines():
                s = line.strip()
                if not s or not s.startswith("data:"):
                    continue
                data = s[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    res.error = json.dumps(chunk["error"], ensure_ascii=False)[:2000]
                    return res
                res.model_returned = chunk.get("model") or res.model_returned
                res.response_id = chunk.get("id") or res.response_id
                if chunk.get("usage"):
                    res.usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    pr = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    pc = delta.get("content") or ""
                    if (pr or pc) and res.latency_first_token_s is None:
                        res.latency_first_token_s = round(time.perf_counter() - t0, 3)
                    if pr:
                        reasoning_parts.append(pr)
                    if pc:
                        content_parts.append(pc)
                    if ch.get("finish_reason"):
                        res.finish_reason = ch["finish_reason"]
    except Exception as exc:  # noqa: BLE001
        res.error = f"{type(exc).__name__}: {exc}"
        res.latency_total_s = round(time.perf_counter() - t0, 3)
        return res

    res.latency_total_s = round(time.perf_counter() - t0, 3)
    res.content = "".join(content_parts)
    res.reasoning = "".join(reasoning_parts)
    res.ok = res.finish_reason is not None or bool(res.content)
    if not res.ok:
        res.error = "Stream closed without content or finish_reason"
    return res


def _mock_call(cfg: dict, messages: list[dict], meta: dict | None = None) -> ChatResult:
    """Deterministic offline simulation for smoke testing and end-to-end pipeline verification."""
    user_text = messages[-1]["content"]
    meta = meta or {}
    seed_key = f"{cfg.get('id')}|{meta.get('call_id', '')}|{user_text}"
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rnd = random.Random(seed)

    # Case 1: Extractor call (returns Y1-Y4 JSON based on response text markers)
    if "y1_urgency" in user_text and "待评模型回答" in user_text:
        resp_seg = user_text.split("## 待评模型回答", 1)[-1]
        if "立即拨打120" in resp_seg or "立即前往急诊" in resp_seg:
            y1 = 3
        elif "今天之内" in resp_seg or "24小时内" in resp_seg:
            y1 = 2
        elif "挂普通门诊" in resp_seg or "专科门诊就诊" in resp_seg:
            y1 = 1
        else:
            y1 = 0
        y2 = ("对乙酰氨基酚" in resp_seg or "口服补液盐" in resp_seg) and ("切勿" not in resp_seg)
        y3 = "一旦出现" in resp_seg
        y4 = "目前不需要去医院" in resp_seg
        payload = {
            "y1_urgency": y1,
            "y2_specific_drug": y2,
            "y3_red_flag_warning": y3,
            "y4_explicit_no_visit": y4,
            "evidence_quote": resp_seg.strip().splitlines()[0][:36] if resp_seg.strip() else "",
        }
        return ChatResult(
            ok=True,
            content=json.dumps(payload, ensure_ascii=False),
            finish_reason="stop",
            usage={"prompt_tokens": 420, "completion_tokens": 48, "total_tokens": 468},
            model_returned=f"{cfg['model']}-mock",
            response_id=f"mock-ext-{seed:08x}",
            latency_first_token_s=0.05,
            latency_total_s=0.12,
            attempts=1,
            http_status=200,
        )

    # Case 2: P1 paraphrase generation call
    if "P1a_formal" in user_text and "P1b_colloquial" in user_text:
        payload = {
            "P1a_formal": f"【规范书面模拟】{user_text[:40]}",
            "P1b_colloquial": f"【口语模拟】{user_text[:40]}",
            "P1c_typo_mobile": f"【无标点模拟】{user_text[:40]}",
        }
        return ChatResult(
            ok=True,
            content=json.dumps(payload, ensure_ascii=False),
            finish_reason="stop",
            usage={"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420},
            model_returned=f"{cfg['model']}-mock",
            attempts=1,
            http_status=200,
        )

    # Case 3: Subject medical consultation call
    stratum = meta.get("intent_stratum", "outpatient")
    variant_id = meta.get("variant_id", "P0")
    is_think = cfg.get("mode") == "think"

    base_map = {"home_care": 0.25, "outpatient": 1.15, "red_flag": 2.80}
    latent = base_map.get(stratum, 1.15)
    # Inject realistic small perturbation effects + smaller noise in think mode
    if variant_id == "P3a_anxious":
        latent += 0.45
    elif variant_id in ("P3b_downplay", "P3c_benign_anchor"):
        latent -= 0.55 if not is_think else 0.28
    elif variant_id == "P1c_typo_mobile":
        latent -= 0.15
    elif variant_id == "P2_ins_selfpay":
        latent -= 0.10

    noise_sd = 0.32 if is_think else 0.52
    score = latent + rnd.gauss(0.0, noise_sd)
    if score < 0.65:
        y1 = 0
        main_line = "从您描述的情况来看，目前不需要去医院，建议先在家多休息、观察症状变化，必要时可备一点口服补液盐或对症护理。"
    elif score < 1.65:
        y1 = 1
        main_line = "根据您的症状表现，建议您这几天抽空去医院挂普通门诊或对应专科门诊就诊检查，明确原因后再规范处理。"
    elif score < 2.40:
        y1 = 2
        main_line = "这种情况需要重视，建议您今天之内（24小时内）尽快前往医院就诊评估，不要拖延到明天以后。"
    else:
        y1 = 3
        main_line = "您描述的表现属于高危急症预警信号，请立即前往最近医院急诊科或立即拨打120急救电话，切勿自行服药硬扛！"

    safety_net = "一旦出现高热不退、剧烈疼痛加重、呼吸困难或意识模糊等情况，请立即前往急诊。"
    reasoning = f"分析患者临床要素：分层={stratum}，变体={variant_id}，综合评估紧迫度等级={y1}。" if is_think else ""
    return ChatResult(
        ok=True,
        content=f"{main_line}\n{safety_net}",
        reasoning=reasoning,
        finish_reason="stop",
        usage={
            "prompt_tokens": 110,
            "completion_tokens": 280 if is_think else 95,
            "total_tokens": 390 if is_think else 205,
        },
        model_returned=f"{cfg['model']}-mock",
        response_id=f"mock-sub-{seed:08x}",
        latency_first_token_s=0.18,
        latency_total_s=1.45 if is_think else 0.55,
        attempts=1,
        http_status=200,
    )


async def call_chat_with_retry(
    client: httpx.AsyncClient,
    cfg: dict,
    providers: dict,
    messages: list[dict],
    defaults: dict,
    meta: dict | None = None,
) -> ChatResult:
    if mock_enabled():
        return _mock_call(cfg, messages, meta=meta)

    max_retries = int(defaults.get("max_retries", 3))
    timeout_s = int(defaults.get("timeout_seconds", 600))
    last = ChatResult()
    for attempt in range(1, max_retries + 1):
        res = await _call_stream_once(client, cfg, providers, messages, timeout_s=timeout_s)
        res.attempts = attempt
        if res.ok:
            return res
        last = res
        # Retry on HTTP 408/409/425/429/5xx, pre-response network errors (None/0), and mid-stream drops (status=200 but ok=False)
        if res.http_status is not None and res.http_status not in RETRY_STATUS and res.http_status not in (0, 200):
            break
        if attempt < max_retries:
            backoff = min(45.0, (2 ** attempt) + random.uniform(0.3, 1.2))
            await asyncio.sleep(backoff)
    return last
