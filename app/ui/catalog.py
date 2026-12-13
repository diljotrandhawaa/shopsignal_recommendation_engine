"""Real product details from REES46 (optional file data/product_lookup.csv).

REES46 has no product names, only category_code (e.g. electronics.audio.headphone),
brand and price, so a display name is built as "<Brand> <last category word>".
Export the file from Databricks with the query in README.md.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EMOJI = {
    "smartphone": "📱", "headphone": "🎧", "notebook": "💻", "tv": "📺", "washer": "🧺",
    "refrigerators": "🧊", "clocks": "⌚", "tablet": "📲", "vacuum": "🧹", "shoes": "👟",
    "camera": "📷", "video": "🎮", "console": "🎮", "kettle": "🫖", "iron": "🧺",
    "electronics": "🔌", "appliances": "🔌", "computers": "🖥️", "apparel": "👕", "furniture": "🛋️",
    "kids": "🧸", "construction": "🔨", "auto": "🚗", "accessories": "👜", "sport": "⚽",
    "medicine": "💊", "country_yard": "🌳", "stationery": "✏️",
}


def load_lookup(path: Path) -> dict[int, dict]:
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype={"product_id": "int64", "category_code": "string", "brand": "string"})
    out = {}
    for r in df.itertuples(index=False):
        out[int(r.product_id)] = {
            "category_code": None if pd.isna(r.category_code) else str(r.category_code),
            "brand": None if pd.isna(r.brand) else str(r.brand),
            "price": None if pd.isna(r.price) else float(r.price),
        }
    return out


def emoji_for(category_code: str | None) -> str:
    if not category_code:
        return "📦"
    parts = category_code.split(".")
    for part in reversed(parts):
        if part in EMOJI:
            return EMOJI[part]
    return "📦"


def display_name(info: dict) -> str:
    brand = (info.get("brand") or "").strip()
    cat = info.get("category_code")
    kind = cat.split(".")[-1].replace("_", " ") if cat else "product"
    return f"{brand.title()} {kind}".strip() if brand else kind.capitalize()


def pretty_category(category_code: str | None) -> str:
    return " › ".join(category_code.split(".")) if category_code else "uncategorised"
