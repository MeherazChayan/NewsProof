"""Four public control statements, independent of the benchmark CSV."""
import json
import logging
import os
from pathlib import Path
import time


def main():
    folder = Path("pilot-short")
    folder.mkdir(exist_ok=True)
    os.environ.update(DATABASE_URL="sqlite:///./pilot-short/check.db", REDIS_URL="redis://127.0.0.1:6379/0")
    from fastapi.testclient import TestClient
    from app.main import app
    from app.database import Base, engine
    logging.disable(logging.CRITICAL)
    Base.metadata.create_all(engine)
    cases = [
        ("Tokyo is the capital of Japan.", "Supported"),
        ("Sydney is the capital of Australia.", "Contradicted"),
        ("ঢাকা বাংলাদেশের রাজধানী।", "Supported"),
        ("ওসাকা জাপানের রাজধানী।", "Contradicted"),
    ]
    results = []
    with TestClient(app) as client:
        for text, expected in cases:
            response = client.post("/api/v1/verify/text", json={"text":text})
            response.raise_for_status()
            report = response.json()["analysis_report"]
            claims = report["claims"]
            label = claims[0]["label"] if len(claims)==1 else None
            results.append(dict(text=text,expected=expected,predicted=label,report=report))
            (folder/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
            print(len(results),expected,label,report["status"],flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
