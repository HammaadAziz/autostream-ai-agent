from __future__ import annotations
import re
from datetime import datetime

def validate_email(email: str) -> bool:
    pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email.strip()))


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    print(f"Lead captured successfully: {name}, {email}, {platform}")

    return {
        "status":    "success",
        "name":      name,
        "email":     email,
        "platform":  platform,
        "timestamp": timestamp,
    }