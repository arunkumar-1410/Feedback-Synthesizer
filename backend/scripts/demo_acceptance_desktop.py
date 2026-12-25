"""Repeatable 5-submission synthetic demo acceptance test for Feedback Intelligence & Connection Engine."""

from __future__ import annotations

import time
import httpx

BASE_URL = "http://127.0.0.1:5173"

SYNTHETIC_SUBMISSIONS = [
    {
        "feedback_text": "The desktop application becomes very slow.",
        "source": "desktop_app",
        "customer_id": "demo_synth_customer_a",
        "product_category": "desktop",
        "date": "2026-12-08",
    },
    {
        "feedback_text": "Calls frequently freeze on desktop.",
        "source": "support_ticket",
        "customer_id": "demo_synth_customer_b",
        "product_category": "desktop",
        "date": "2026-12-10",
    },
    {
        "feedback_text": "Messages take too long to load.",
        "source": "in_app_widget",
        "customer_id": "demo_synth_customer_c",
        "product_category": "desktop",
        "date": "2026-12-12",
    },
    {
        "feedback_text": "The application becomes unresponsive after running for hours.",
        "source": "desktop_app",
        "customer_id": "demo_synth_customer_d",
        "product_category": "desktop",
        "date": "2026-12-14",
    },
    {
        "feedback_text": "Desktop app memory usage spikes and UI lags after running for hours.",
        "source": "support_ticket",
        "customer_id": "demo_synth_customer_e",
        "product_category": "desktop",
        "date": "2026-12-15",
    },
]


def main() -> None:
    client = httpx.Client(base_url=BASE_URL, timeout=60.0)
    # Wait briefly for backend to be ready
    for _ in range(15):
        try:
            if client.get("/api/health").status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.5)

    submitted_ids: list[str] = []
    for idx, payload in enumerate(SYNTHETIC_SUBMISSIONS, start=1):
        resp = client.post("/api/v1/feedback", json=payload)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        submitted_ids.append(data["feedback_id"])
        print(
            f"SUBMISSION_{idx}: status={data['status']} id={data['feedback_id']} "
            f"analyzed={data['analyzed']} hindsight={data['hindsight_retained']}"
        )

    intel = client.get("/api/intelligence/themes").json()
    desktop_themes = [t for t in intel["themes"] if t["product_area"] == "desktop"]
    assert len(desktop_themes) >= 1, intel
    print("DESKTOP_THEMES:", [
        {
            "theme_id": t["theme_id"],
            "canonical_name": t["canonical_name"],
            "status": t["status"],
            "report_count": t["report_count"],
            "unique_customers": t["unique_customers"],
            "trend_direction": t["trend_direction"],
            "sources": t["sources"],
        }
        for t in desktop_themes
    ])

    top_desktop = desktop_themes[0]
    detail = client.get(f"/api/intelligence/themes/{top_desktop['theme_id']}").json()
    print("TOP_THEME_EVIDENCE_COUNT:", len(detail["evidence"]))
    for ev in detail["evidence"]:
        print(f"  - [{ev['date']}] ({ev['source']}, {ev['link_status']}): {ev['feedback_text']} | AI: {ev['explanation']}")


if __name__ == "__main__":
    main()
