"""DATA226 live demo: pick a customer, shop (view, drag to cart, buy), then ask the ShopSignal-ALS model.

Run from this folder:  streamlit run app.py
Events use the silver-table schema: user_id, product_id, event_type (view | cart | purchase), event_time (UTC),
plus session_id. Removing an item from the cart is not an event; it simply leaves the cart.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from api_client import RecoClient
from catalog import display_name, emoji_for, load_lookup, pretty_category
from evaluation import HoldoutEvaluator

HERE = Path(__file__).parent
LOG_DIR = HERE / "session_logs"
K = 10  # recommendations shown; the report gives model-wide metrics at K = 5, 10 and 20

st.set_page_config(page_title="DATA226 Recommender Demo", page_icon="🛒", layout="wide")
storefront = components.declare_component("storefront", path=str(HERE / "storefront"))

AVATARS = ["👩🏽", "👨🏿", "👵🏻", "🧑🏾‍🦱", "👩🏼‍🦰", "🧔🏻", "👨🏽‍🦳", "👩🏿‍🦱", "🧕🏽", "👳🏾‍♂️",
           "👱🏼‍♀️", "🧑🏻‍🦲", "👴🏾", "👩🏻‍🦳", "🧑🏿", "👨🏼‍🦰", "👩🏾", "🧓🏽", "👨🏻", "👩🏽‍🦱",
           "🧑🏼", "👨🏿‍🦲", "👱🏾‍♂️", "👩🏻", "🧔🏾"]
COLORS = ["#ffd6e0", "#d6f5ff", "#e4dcff", "#d9f7d9", "#fff1c9", "#ffe0cc", "#dff0ff", "#f3d9ff", "#d5f2ea", "#ffe6f2",
          "#e8f7c8", "#dcdcff", "#ffeccf", "#cff2ff", "#f7dcdc", "#e1f5d6", "#fde2ff", "#d8ecff", "#fff4d6", "#e6ffe9",
          "#ffd9cc", "#e0e7ff", "#f0ffd6", "#ffe1ec", "#d6fff5"]


@st.cache_data
def load_data():
    users = pd.read_csv(HERE / "data" / "demo_users.csv")["user_id"].astype("int64").tolist()[:25]
    listing = json.loads((HERE / "data" / "demo_products.json").read_text(encoding="utf-8"))["products"]
    lookup = load_lookup(HERE / "data" / "product_lookup.csv")
    names_path = HERE / "data" / "product_names.json"
    names = {int(k): v for k, v in json.loads(names_path.read_text(encoding="utf-8"))["names"].items()} \
        if names_path.is_file() else {}
    products = []
    for p in listing:
        p = dict(p, id=int(p["product_id"]))
        p["title"] = names.get(p["id"], {}).get("name", p["title"])  # same name in store and on cards
        info = lookup.get(p["id"])
        if info:  # REES46 brand / category / price win over the demo copy
            p["brand"] = info["brand"] or p["brand"]
            p["category"] = info["category_code"] or p["category"]
            if info["price"] is not None:
                p["price"] = round(info["price"], 2)
        p["category"] = pretty_category(p["category"])
        products.append(p)
    return users, products, lookup, names


USERS, PRODUCTS, LOOKUP, NAMES = load_data()
EVAL = st.cache_resource(lambda: HoldoutEvaluator(HERE / "data"))()
PROD = {p["id"]: p for p in PRODUCTS}


def card_details(pid: int) -> dict | None:
    """Name, emoji, brand, category, price for a recommended product. Brand/category/price from REES46
    (product_lookup.csv); display name from product_names.json; storefront copy as a fallback."""
    info, nm, p = LOOKUP.get(pid), NAMES.get(pid, {}), PROD.get(pid)
    if not (info or nm or p):
        return None
    cat = (info or {}).get("category_code") or nm.get("category") or (p and p["category"].replace(" › ", "."))
    price = (info or {}).get("price")
    if price is None and p:
        price = p["price"]
    return {"name": nm.get("name") or (p and p["title"]) or display_name(info),
            "emoji": nm.get("emoji") or (p["emoji"] if p else emoji_for(cat)),
            "brand": (info or {}).get("brand") or (p and p["brand"]) or "",
            "category": pretty_category(cat) if cat else "", "price": price}
AVATAR = {uid: (AVATARS[i % 25], COLORS[i % 25]) for i, uid in enumerate(USERS)}

try:
    client = RecoClient(st.secrets)
except Exception:
    client = RecoClient(None)

# ---------------- state ----------------
ss = st.session_state
for k_, v_ in dict(user_id=None, session_id=None, events=[], consumed=0, checked_out=False,
                   recs=None, rec_error=None, log_path=None, raw=None).items():
    ss.setdefault(k_, v_)


def log(event_type: str, product_id: int):
    ss.events.append({"session_id": ss.session_id, "user_id": ss.user_id, "product_id": int(product_id),
                      "event_type": event_type,
                      "event_time": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def start_session(uid: int):
    ss.user_id, ss.session_id = int(uid), uuid.uuid4().hex[:12]
    ss.events, ss.consumed, ss.checked_out = [], 0, False
    ss.recs, ss.rec_error, ss.log_path, ss.raw = None, None, None, None


def reset_user():
    ss.user_id = ss.session_id = None


def finish_order():
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"session_{ss.session_id}_user_{ss.user_id}.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in ss.events) + "\n", encoding="utf-8")
    ss.log_path, ss.checked_out = str(path), True


def render_sidebar():
    with st.sidebar:
        st.header("📜 Event log")
        if client.mock:
            st.warning("MOCK MODE: no model API configured. Recommendations are fake.", icon="⚠️")
        elif client.health():
            st.success("ShopSignal-ALS model API ready", icon="✅")
        else:
            st.error(f"API not ready at {client.health_url}. Is the Docker container running?", icon="🛑")
        if not ss.user_id:
            st.caption("Pick a customer to start a session.")
            return
        st.markdown(f"**Customer** `{ss.user_id}`  \n**Session** `{ss.session_id}`")
        counts = {t: sum(e["event_type"] == t for e in ss.events) for t in ("view", "cart", "purchase")}
        c = st.columns(3)
        for col, (t, n) in zip(c, counts.items()):
            col.metric(t, n)
        if ss.events:
            df = pd.DataFrame(ss.events)[["event_time", "event_type", "product_id"]]
            df["event_time"] = df["event_time"].str[11:19]
            st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
        st.button("↩ Switch customer", on_click=reset_user, width="stretch")


def render_scorecard(user_id: int, rec_ids: list[int], bought: list[int]):
    """This customer's metrics on held-out test data next to the model-wide averages (same split, same K)."""
    res, model = EVAL.evaluate(user_id, rec_ids, K), EVAL.model
    st.markdown(f"#### 📏 How good are these {K}? Checked against held-out test data")
    st.caption("Held-out data: the 20% of this customer's Jan–Mar 2020 events that were set aside before training "
               "(random split, seed 226). The model never saw them. Each recommended product counts as a hit if the "
               "customer interacted with it in that held-out data.")
    any_r = res["any_interaction"]
    if any_r:
        st.markdown(f"**{any_r['hits']} of these {K} products** are in this customer's held-out data "
                    f"({any_r['targets']} held-out products in total).")
    rows = [("Hit rate", "hit_rate", True), ("Precision", "precision", True),
            ("Recall", "recall", True), ("NDCG", "ndcg", False)]
    fmt = lambda v, pct: "n/a" if v is None else (f"{v:.0%}" if pct else f"{v:.3f}")
    head = (f"| Metric @{K} | This customer: any interaction | Model average: any interaction | "
            f"This customer: purchases | Model average: purchases |\n|---|---:|---:|---:|---:|\n")
    body = ""
    for label, key, pct in rows:
        cells = []
        for o in ("any_interaction", "purchase"):
            mine = res[o][key] if res[o] else None
            cells += [f"**{fmt(mine, pct)}**", fmt(model["outcomes"][o][key], pct)]
        body += f"| {label} | " + " | ".join(cells) + " |\n"
    st.markdown(head + body)
    n_any, n_pur = model["outcomes"]["any_interaction"]["evaluated_users"], model["outcomes"]["purchase"]["evaluated_users"]
    notes = [f"Model averages: ShopSignal-ALS over all {n_any:,} held-out customers (purchases: {n_pur:,} customers with "
             f"a held-out purchase), computed with the same code; MLflow run {model['run_id'][:8]}."]
    if not res["purchase"]:
        notes.append("This customer has no held-out purchases, so the purchase columns do not apply (n/a).")
    notes.append("One customer is a single draw: hit rate is 0% or 100% per customer, and the average is what "
                 "measures the model.")
    st.caption(" ".join(notes))
    if bought:
        overlap = len(set(bought) & set(rec_ids))
        st.caption(f"Today's live session: {overlap} of the {len(bought)} products bought in this demo appear in the "
                   f"list. The model does not use the live session, so this is not a model metric.")


# ---------------- 1. pick a customer ----------------
if ss.user_id is None:
    st.markdown("<h1 style='text-align:center;margin-bottom:0'>Who's shopping today?</h1>"
                "<p style='text-align:center;color:#666'>Pick a customer to start a shopping session.</p>",
                unsafe_allow_html=True)
    css = [".st-key-usergrid {max-width: 560px; margin: 0 auto;}",
           ".st-key-usergrid button {aspect-ratio: 1 / 1; height: auto; border: none; border-radius: 18px;"
           " transition: transform .12s, box-shadow .12s;}",
           ".st-key-usergrid button:hover {transform: scale(1.06); box-shadow: 0 6px 18px rgba(0,0,0,.15);}",
           ".st-key-usergrid button p {font-size: 2.9rem; line-height: 1;}"]
    css += [f".st-key-u{uid} button {{background: {AVATAR[uid][1]};}}" for uid in USERS]
    st.markdown("<style>" + "\n".join(css) + "</style>", unsafe_allow_html=True)
    with st.container(key="usergrid"):
        for row in range(0, 25, 5):
            for col, uid in zip(st.columns(5, gap="small"), USERS[row:row + 5]):
                col.button(AVATAR[uid][0], key=f"u{uid}", on_click=start_session, args=(uid,), width="stretch")
    render_sidebar()
    st.stop()

avatar, color = AVATAR[ss.user_id]

# ---------------- 2. shop ----------------
if not ss.checked_out:
    st.markdown(f"<h2 style='margin-bottom:0'><span style='background:{color};border-radius:12px;padding:2px 10px'>"
                f"{avatar}</span>&nbsp; Welcome back! Here's what's popular today</h2>", unsafe_allow_html=True)
    payload = [dict({k: p[k] for k in ("id", "title", "category", "price", "emoji", "bullets", "description")},
                    brand=p["brand"].title()) for p in PRODUCTS]
    note = ""
    val = storefront(products=payload, token=ss.session_id, note=note, key=f"store_{ss.session_id}", default=None)
    if val and val.get("token") == ss.session_id:
        for e in val["log"][ss.consumed:]:
            log(e["type"], e["product_id"])
        ss.consumed = len(val["log"])
        if val.get("checkout"):
            finish_order()
            st.rerun()
    render_sidebar()
    st.stop()

# ---------------- 3. order placed -> recommendations ----------------
bought = [e["product_id"] for e in ss.events if e["event_type"] == "purchase"]
st.markdown(f"<h2><span style='background:{color};border-radius:12px;padding:2px 10px'>{avatar}</span>"
            f"&nbsp; Order placed, thank you!</h2>", unsafe_allow_html=True)
st.write("You bought: " + ", ".join(f"{PROD[p]['emoji']} {PROD[p]['title']}" for p in bought))
with st.expander(f"Session log: {len(ss.events)} events (silver-table schema)"):
    st.dataframe(pd.DataFrame(ss.events), hide_index=True, width="stretch")
    st.download_button("Download session log (JSON)", json.dumps(ss.events, indent=2),
                       file_name=f"session_{ss.session_id}.json", mime="application/json")

st.subheader("✨ Recommended for you")
st.caption("Live output of the ShopSignal-ALS model: this customer's learned vector scored against every product "
           "(trained on 80% of Jan–Mar 2020 events). Today's session is logged for the next retrain; it does not change these live.")
if st.button(f"Generate my top {K} recommendations", type="primary"):
    with st.spinner("Asking the ALS model…"):
        try:
            ss.recs, ss.rec_error = client.recommend(ss.user_id, K), None
            ss.raw = client.last
        except Exception as exc:
            ss.recs, ss.rec_error = None, str(exc)
if ss.rec_error:
    st.error(f"Model API call failed: {ss.rec_error}")
if ss.recs:
    if client.mock:
        st.warning("MOCK recommendations (no API configured). Do not present them as model output.")
    rec_ids = [int(r["product_id"]) for r in ss.recs]
    if not client.mock:
        render_scorecard(ss.user_id, rec_ids, bought)
    for r in ss.recs:
        pid = int(r["product_id"])
        d = card_details(pid)
        held = EVAL.heldout_types(ss.user_id, pid)
        tags = []
        if held:
            tags.append("<span style='background:#e7f6f2;color:#067d62;border-radius:10px;padding:1px 8px'>"
                        "&#10003; in held-out data (" + ", ".join(held) + ")</span>")
        tags.append(f"<span style='color:#666'>{EVAL.history_label(ss.user_id, pid)}</span>")
        tag_html = "  \n<span style='font-size:13px'>" + " &nbsp;·&nbsp; ".join(tags) + "</span>"
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 7, 2], vertical_alignment="center")
            if d:
                c1.markdown(f"<div style='font-size:46px;text-align:center'>{d['emoji']}</div>", unsafe_allow_html=True)
                sub = " · ".join(x for x in (f"by {d['brand'].title()}" if d["brand"] else "", d["category"]) if x)
                price = f"  \n**${d['price']:,.2f}**" if d["price"] is not None else ""
                c2.markdown(f"**{d['name']}**  \n<span style='color:#666'>{sub}</span>{price}{tag_html}",
                            unsafe_allow_html=True)
            else:
                c1.markdown("<div style='font-size:46px;text-align:center'>📦</div>", unsafe_allow_html=True)
                c2.markdown(f"**Product #{pid}**{tag_html}", unsafe_allow_html=True)
            c3.markdown(f"<div style='text-align:right'><b>#{r['rank']}</b><br>"
                        f"<span style='color:#666;font-size:13px'>score {r['score']:.3f}<br>id {pid}</span></div>",
                        unsafe_allow_html=True)
    if ss.get("raw") and not client.mock:
        with st.expander("🔍 Raw model API response (exactly what the ShopSignal-ALS model returned)"):
            st.caption(f"POST {client.url}  ·  body {json.dumps(ss.raw['request'])}  ·  "
                       f"HTTP {ss.raw['status']} in {ss.raw['ms']:.0f} ms  ·  API key sent in a header, not shown")
            st.json(ss.raw["response"])

c1, c2 = st.columns(2)
c1.button("🔁 Shop again as this customer", on_click=start_session, args=(ss.user_id,))
c2.button("👥 Pick another customer", on_click=reset_user)
render_sidebar()
