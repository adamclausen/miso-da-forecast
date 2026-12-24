"""Generate a concise 2-3 sentence Daily Risk Brief from NWS alerts, headlines, and tomorrow's bids.

Uses Gemini (`gemini-2.5-flash`) when `GEMINI_API_KEY` is set (~500-800 tokens/day).
Falls back cleanly to a deterministic rule-based summary if no key is configured,
so the daily GitHub Actions workflow and dashboard never break.

Output:
  reports/risk_brief.json
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

HEADLINES_PATH = Path("reports/headlines.json")
CHAL_SUM_PATH = Path("reports/challenger_summary.json")
OUT_PATH = Path("reports/risk_brief.json")

GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3-flash-preview", "gemini-2.0-flash")
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

logger = logging.getLogger(__name__)


def _fallback_brief(news: dict, chal: dict, reason: str | None = None) -> dict:
    alerts = news.get("alerts", [])
    nng = news.get("nng_notices", [])
    headlines = news.get("headlines", [])
    a_hrs = chal.get("model_a", {}).get("active_hrs_latest", 0)
    c_hrs = chal.get("challenger", {}).get("active_hrs_latest", 0)
    latest_d = chal.get("latest_date", "tomorrow")

    severe = [a for a in alerts if str(a.get("severity", "")).lower() in ("severe", "extreme")]
    risk_keywords = ("blizzard", "outage", "emergency", "freeze", "coal plant", "max gen", "polar vortex", "spike")
    flagged = [h["title"] for h in headlines if any(k in h.get("title", "").lower() for k in risk_keywords)]

    if severe or nng or len(flagged) >= 2:
        level = "AMBER"
        lead = severe[0]["event"] if severe else (f"NNG {nng[0]['notice_type']}" if nng else "multiple grid/weather risk headlines")
        nng_txt = f", {len(nng)} active NNG notice(s)" if nng else ""
        summary = (
            f"Elevated caution for {latest_d}: {lead} active in Twin Cities/region "
            f"({len(flagged)} risk-flagged headlines{nng_txt}). Models still favor evening INC bids "
            f"(Model A: {a_hrs} hrs, Ensemble: {c_hrs} hrs)—monitor for unexpected outages, OFOs, or congestion."
        )
    else:
        level = "GREEN"
        summary = (
            f"No severe regional alerts or NNG critical notices flagged for {latest_d}. "
            f"Model A proposes {a_hrs} hrs and Ensemble proposes {c_hrs} hrs under normal risk conditions."
        )
    src = f"rule-based ({reason})" if reason else "rule-based (add GEMINI_API_KEY secret for AI brief)"
    return {"level": level, "source": src, "summary": summary}


def _discover_flash_models(api_key: str) -> list[str]:
    """Query Google's models endpoint for active flash models supporting generateContent."""
    try:
        r = requests.get(GEMINI_BASE, params={"key": api_key}, timeout=15)
        if r.status_code != 200:
            return list(GEMINI_MODELS)
        found: list[str] = []
        for m in r.json().get("models", []):
            name = str(m.get("name", "")).removeprefix("models/")
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            low = name.lower()
            if "flash" in low and not any(bad in low for bad in ("tts", "image", "audio", "embedding", "live")):
                found.append(name)
        # Prefer newest non-lite stable names first
        found.sort(key=lambda n: (int("preview" in n or "exp" in n), int("lite" in n), n), reverse=False)
        return found + [m for m in GEMINI_MODELS if m not in found]
    except Exception:
        return list(GEMINI_MODELS)


def _call_gemini(api_key: str, news: dict, chal: dict) -> tuple[dict | None, str | None]:
    alerts_txt = "\n".join(f"- [{a.get('severity')}] {a.get('headline')}" for a in news.get("alerts", [])) or "None"
    nng_txt = "\n".join(
        f"- [{n.get('notice_type')}] {n.get('subject')} (posted {n.get('posted')})"
        for n in news.get("nng_notices", [])
    ) or "None"
    hl_txt = "\n".join(f"- [{h.get('category')}] {h.get('title')}" for h in news.get("headlines", [])) or "None"
    prompt = (
        "You are a concise power-market risk assistant for MISO MINN.HUB (Minneapolis/St. Paul) "
        "virtual Day-Ahead INC trading. Given today's active NWS alerts, Northern Natural Gas (NNG) "
        "critical pipeline notices/OFOs, headlines, and tomorrow's proposed paper bids, reply with strict JSON: "
        "{\"level\": \"GREEN\"|\"AMBER\"|\"RED\", "
        "\"summary\": \"<2 short plain-English sentences focusing ONLY on tail/outage/pipeline/weather risks>\"}.\n\n"
        f"Latest Target Date: {chal.get('latest_date')}\n"
        f"Model A hrs: {chal.get('model_a', {}).get('active_hrs_latest')} | "
        f"Model D hrs: {chal.get('model_d', {}).get('active_hrs_latest')} | "
        f"Ensemble hrs: {chal.get('challenger', {}).get('active_hrs_latest')}\n"
        f"NWS Alerts:\n{alerts_txt}\n\nNNG Critical Pipeline Notices:\n{nng_txt}\n\nHeadlines:\n{hl_txt}"
    )
    last_err = None
    for model_name in _discover_flash_models(api_key)[:6]:
        try:
            url = f"{GEMINI_BASE}/{model_name}:generateContent"
            r = requests.post(
                url,
                params={"key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
                },
                timeout=25,
            )
            if r.status_code != 200:
                last_err = f"{model_name} HTTP {r.status_code}"
                logger.warning("Gemini %s failed: HTTP %d %s", model_name, r.status_code, r.text[:200])
                continue
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            level = str(parsed.get("level", "AMBER")).upper()
            if level not in ("GREEN", "AMBER", "RED"):
                level = "AMBER"
            return {"level": level, "source": model_name, "summary": str(parsed.get("summary", "")).strip()}, None
        except Exception as exc:
            last_err = f"{model_name} {type(exc).__name__}"
            logger.warning("Gemini %s error: %s", model_name, exc)
    return None, last_err


def generate_risk_brief() -> dict:
    news = json.loads(HEADLINES_PATH.read_text()) if HEADLINES_PATH.exists() else {"alerts": [], "headlines": []}
    chal = json.loads(CHAL_SUM_PATH.read_text()) if CHAL_SUM_PATH.exists() else {}

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    result = None
    err = None
    if api_key:
        result, err = _call_gemini(api_key, news, chal)
    if result is None:
        result = _fallback_brief(news, chal, reason=err)

    result["generated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Saved risk brief (%s, %s) -> %s", result["level"], result["source"], OUT_PATH)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    generate_risk_brief()
