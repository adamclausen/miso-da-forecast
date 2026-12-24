"""Fetch free NWS Twin Cities alerts + targeted MISO/Upper Midwest/Gas RSS headlines.

Saves compact JSON to `reports/headlines.json` for the dashboard situational-awareness
tile (human "don't step in front of a train" veto — NOT fed into ML models).

Sources (zero API keys):
  - NWS Active Alerts API (Minneapolis/St. Paul: 44.8848, -93.2223)
  - Northern Natural Gas (NNG) Critical Notices / OFOs (FERC-mandated public JSON API)
  - Google News RSS:
      * MISO Grid (includes FERC/reliability rulings)
      * MN / Upper Midwest (weather extremes, Xcel, nuclear/coal outages)
      * Gas / LNG / Macro (Henry Hub, natural gas, LNG, Canada/Manitoba tariffs/freeze)
"""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests

OUT_PATH = Path("reports/headlines.json")
NWS_URL = "https://api.weather.gov/alerts/active?point=44.8848,-93.2223"
NNG_CRITICAL_URL = "https://www.northernnaturalgas.com/wp-json/api/notices/critical"
NNG_PORTAL_URL = "https://www.northernnaturalgas.com/informational-postings/notices/critical/"

RSS_FEEDS: tuple[tuple[str, str, int], ...] = (
    (
        "MN / Upper Midwest",
        'https://news.google.com/rss/search?q='
        + quote('(Minnesota OR "Twin Cities" OR "North Dakota" OR "South Dakota") ("power outage" OR "Xcel" OR "nuclear" OR "blizzard" OR "extreme cold" OR "coal plant") when:7d')
        + "&hl=en-US&gl=US&ceid=US:en",
        3,
    ),
    (
        "MISO Grid",
        "https://news.google.com/rss/search?q="
        + quote('"MISO" (grid OR "power" OR "outage" OR "alert" OR "emergency" OR "FERC") when:7d')
        + "&hl=en-US&gl=US&ceid=US:en",
        3,
    ),
    (
        "Gas / LNG / Macro",
        "https://news.google.com/rss/search?q="
        + quote('("Henry Hub" OR "natural gas" OR "LNG") (spike OR freeze OR outage OR storage OR tariff OR Canada) when:3d')
        + "&hl=en-US&gl=US&ceid=US:en",
        3,
    ),
)

logger = logging.getLogger(__name__)


def fetch_headlines(out_path: Path = OUT_PATH) -> dict:
    alerts: list[dict] = []
    try:
        r = requests.get(NWS_URL, timeout=15, headers={"User-Agent": "miso-da-forecast"})
        r.raise_for_status()
        for feat in r.json().get("features", [])[:3]:
            p = feat.get("properties", {})
            alerts.append(
                {
                    "severity": str(p.get("severity", "Alert")),
                    "event": str(p.get("event", "Weather Alert")),
                    "headline": str(p.get("headline", "")),
                    "url": str(p.get("@id", "")),
                }
            )
    except Exception as exc:
        logger.warning("NWS alert fetch failed: %s", exc)

    nng_notices: list[dict] = []
    try:
        r = requests.get(NNG_CRITICAL_URL, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        rows = r.json().get("data", {}).get("data", [])
        for row in rows[:5]:
            ntype = str(row.get("noticeType", "Critical Notice")).strip()
            subj = str(row.get("subject", "")).strip()
            nid = str(row.get("noticeId", "")).strip()
            posted = str(row.get("postDateTime", "")).strip()
            eff = str(row.get("effectiveDateTime", "")).strip()
            if subj:
                nng_notices.append(
                    {
                        "notice_type": ntype,
                        "notice_id": nid,
                        "subject": subj,
                        "posted": posted,
                        "effective": eff,
                        "url": NNG_PORTAL_URL,
                    }
                )
    except Exception as exc:
        logger.warning("NNG Critical Notices fetch failed: %s", exc)

    items: list[dict] = []
    for cat, url, limit in RSS_FEEDS:
        try:
            r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            root = ET.fromstring(r.text)
            for it in root.findall("./channel/item")[:limit]:
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                pub = (it.findtext("pubDate") or "")[:22].strip()
                if title:
                    items.append({"category": cat, "title": title, "url": link, "published": pub})
        except Exception as exc:
            logger.warning("RSS fetch failed for %s: %s", cat, exc)

    payload = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "alerts": alerts,
        "nng_notices": nng_notices,
        "headlines": items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("Saved %d NWS alerts, %d NNG notices, and %d headlines -> %s", len(alerts), len(nng_notices), len(items), out_path)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    fetch_headlines()
