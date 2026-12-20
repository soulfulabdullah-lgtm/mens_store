import os
import uuid
import base64
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from groq import Groq
except ImportError:
    Groq = None

st.set_page_config(page_title="Men's Store", page_icon="🛍️", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKGROUND_FILE = "shop.webp"                  # project folder mein is naam ki image honi chahiye
WHATSAPP_NUMBER = "923497812430"               # 92 + number without leading 0, e.g. 0300-1234567 -> 923001234567

CATEGORIES = {
    "Perfumes": "🧴",
    "Shirts": "👔",
    "T-Shirts": "👕",
    "Pants": "👖",
    "Jackets": "🧥",
    "Shoes": "👞",
    "Watches": "⌚",
    "Accessories": "👜",
}

# To add photos to a product, add an "images" list, for example:
# "images": ["products/oud-royale-1.webp", "products/oud-royale-2.webp"]
# Products without "images" show their emoji instead.
PRODUCTS = [
    {"id": 1, "name": "Oud Royale", "category": "Perfumes", "price": 4500, "rating": 4.8, "stock": 12, "emoji": "🧴", "sizes": ["50ml", "100ml"], "desc": "Rich oud with amber and sandalwood. Best for evening events."},
    {"id": 2, "name": "Fresh Aqua", "category": "Perfumes", "price": 3200, "rating": 4.5, "stock": 3, "emoji": "🧴", "sizes": ["50ml", "100ml"], "desc": "Citrus and marine notes. Great for daily office wear."},
    {"id": 3, "name": "Dark Leather", "category": "Perfumes", "price": 5200, "rating": 4.7, "stock": 0, "emoji": "🧴", "sizes": ["100ml"], "desc": "Smoky leather with vanilla. Bold and confident."},
    {"id": 4, "name": "White Formal Shirt", "category": "Shirts", "price": 2200, "rating": 4.4, "stock": 20, "emoji": "👔", "sizes": ["M", "L", "XL"], "desc": "Cotton formal shirt, wrinkle resistant, ideal for work and meetings."},
    {"id": 5, "name": "Linen Summer Shirt", "category": "Shirts", "price": 2600, "rating": 4.6, "stock": 8, "emoji": "👔", "sizes": ["M", "L", "XL"], "desc": "Light linen, perfect for hot weather and summer outings."},
    {"id": 6, "name": "Printed Polo", "category": "T-Shirts", "price": 1800, "rating": 4.2, "stock": 25, "emoji": "👕", "sizes": ["M", "L", "XL"], "desc": "Breathable cotton with a modern print, casual and smart."},
    {"id": 7, "name": "Plain Black Tee", "category": "T-Shirts", "price": 1200, "rating": 4.3, "stock": 30, "emoji": "👕", "sizes": ["S", "M", "L", "XL"], "desc": "Basic black tee that goes with any outfit."},
    {"id": 8, "name": "Classic Black Pant", "category": "Pants", "price": 2800, "rating": 4.5, "stock": 10, "emoji": "👖", "sizes": ["30", "32", "34"], "desc": "Slim-fit formal trousers with stretch fabric for office wear."},
    {"id": 9, "name": "Denim Blue Jeans", "category": "Pants", "price": 3500, "rating": 4.6, "stock": 15, "emoji": "👖", "sizes": ["30", "32", "34"], "desc": "Straight-cut denim in a mid-wash, durable and casual."},
    {"id": 10, "name": "Bomber Jacket", "category": "Jackets", "price": 6500, "rating": 4.7, "stock": 5, "emoji": "🧥", "sizes": ["M", "L", "XL"], "desc": "Lightweight bomber jacket, great for winter evenings."},
    {"id": 11, "name": "Leather Biker Jacket", "category": "Jackets", "price": 9800, "rating": 4.9, "stock": 2, "emoji": "🧥", "sizes": ["L", "XL"], "desc": "Genuine leather with a premium finish, bold street style."},
    {"id": 12, "name": "White Sneakers", "category": "Shoes", "price": 4200, "rating": 4.5, "stock": 9, "emoji": "👟", "sizes": ["40", "42", "44"], "desc": "Everyday sneakers with a comfortable sole."},
    {"id": 13, "name": "Brown Leather Shoes", "category": "Shoes", "price": 5500, "rating": 4.6, "stock": 6, "emoji": "👞", "sizes": ["40", "42", "44"], "desc": "Formal leather shoes for weddings and the office."},
    {"id": 14, "name": "Steel Analog Watch", "category": "Watches", "price": 7500, "rating": 4.4, "stock": 4, "emoji": "⌚", "sizes": ["Free Size"], "desc": "Stainless steel, water resistant classic watch."},
    {"id": 15, "name": "Smart Fitness Watch", "category": "Watches", "price": 8900, "rating": 4.1, "stock": 7, "emoji": "⌚", "sizes": ["Free Size"], "desc": "Tracks steps, heart rate and notifications."},
    {"id": 16, "name": "Leather Belt", "category": "Accessories", "price": 1500, "rating": 4.3, "stock": 18, "emoji": "🔗", "sizes": ["32", "34", "36"], "desc": "Genuine leather belt with a classic buckle."},
    {"id": 17, "name": "Slim Wallet", "category": "Accessories", "price": 1300, "rating": 4.2, "stock": 14, "emoji": "👛", "sizes": ["Free Size"], "desc": "Slim design with 6 card slots."},
    {"id": 18, "name": "Baseball Cap", "category": "Accessories", "price": 900, "rating": 4.0, "stock": 22, "emoji": "🧢", "sizes": ["Free Size"], "desc": "Cotton cap with an adjustable strap."},
]

LOOKUP = {p["id"]: p for p in PRODUCTS}
IDX = {p["id"]: i for i, p in enumerate(PRODUCTS)}
COUPONS = {"EID20": 20, "WELCOME10": 10}   # percent discount
DELIVERY_FEE = 300
FREE_DELIVERY_ABOVE = 5000

# How much each action says about the user's interest
INTEREST_WEIGHTS = {"wishlist": 3, "cart": 2, "purchase": 5, "category": 1}

CSS = """
<style>
#MainMenu, footer { visibility: hidden; }

.stApp {
    background-color: #0b0b12;
}
.stApp, .stApp p, .stApp span, .stApp label, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {
    color: #ffffff !important;
}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {
    color: #e5e7eb !important;
    font-size: 0.95rem;
}

[data-testid="stSidebar"] {
    background: rgba(5, 5, 12, 0.94) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.35);
}

[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    color: #ffffff !important;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: none; }
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(8, 8, 16, 0.9) !important;
    border: 1px solid rgba(255, 255, 255, 0.35) !important;
    border-radius: 16px;
    animation: fadeUp 0.45s ease backwards;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.7);
    border-color: #facc15 !important;
}

/* Product photo with hover zoom */
.zoom-box {
    overflow: hidden;
    border-radius: 12px;
    height: 260px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #111827;
}
.zoom-box img {
    max-height: 100%;
    max-width: 100%;
    object-fit: contain;
    transition: transform 0.3s ease;
}
.zoom-box:hover img {
    transform: scale(1.12);
}

div[data-testid="stAlert"] {
    background: #111827 !important;
    border: 1px solid rgba(255, 255, 255, 0.35);
    border-radius: 12px;
}
div[data-testid="stAlert"] * {
    color: #ffffff !important;
    font-weight: 500;
}

div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {
    background: #111827 !important;
    border: 1px solid #9ca3af !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea,
div[data-baseweb="select"] span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

.stButton > button, .stLinkButton > a {
    background: #111827 !important;
    color: #ffffff !important;
    border: 1px solid #ffffff !important;
    font-weight: 600;
    border-radius: 10px;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stButton > button p, .stLinkButton > a p {
    color: #ffffff !important;
}
.stButton > button:hover, .stLinkButton > a:hover {
    background: #facc15 !important;
    border-color: #facc15 !important;
}
.stButton > button:hover p, .stLinkButton > a:hover p {
    color: #000000 !important;
}
.stButton > button:disabled {
    opacity: 0.45;
}
div[data-testid="stFormSubmitButton"] button {
    background: #facc15 !important;
    border-color: #facc15 !important;
}
div[data-testid="stFormSubmitButton"] button p {
    color: #000000 !important;
    font-weight: 700;
}

button[data-baseweb="tab"] p {
    color: #ffffff !important;
    font-weight: 600;
    font-size: 1.05rem;
}
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #facc15 !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #facc15 !important;
}

[data-testid="stChatMessage"] {
    background: rgba(17, 24, 39, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 12px;
    padding: 8px;
}

@keyframes shimmer {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.hero {
    background: linear-gradient(270deg, #0f172a, #1e3a8a, #6d28d9);
    background-size: 600% 600%;
    animation: shimmer 8s ease infinite;
    padding: 24px;
    border-radius: 16px;
    margin-bottom: 12px;
    border: 1px solid rgba(255, 255, 255, 0.3);
}
</style>
"""


@st.cache_data
def load_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def set_background(image_name=BACKGROUND_FILE):
    path = os.path.join(BASE_DIR, image_name)
    try:
        encoded = load_image_base64(path)
    except FileNotFoundError:
        st.warning(f"Background image '{image_name}' not found. Put it in the project folder.")
        return
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(0,0,0,0.78), rgba(0,0,0,0.78)),
                              url("data:image/webp;base64,{encoded}");
            background-size: cover;
            background-attachment: fixed;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_groq_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def init_state():
    defaults = {
        "cart": {},                                   # "pid|size" -> qty
        "wishlist": set(),
        "stock": {p["id"]: p["stock"] for p in PRODUCTS},
        "chat": [],
        "orders": [],
        "coupon": None,
        "interest": {},                               # product id -> interest score
        "cat_interest": {},                           # category -> interest score
        "guide_seen": False,
        "last_link": None,                            # WhatsApp link of the latest order
        "last_order_id": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

def unique_key(base):
    """Return a widget key that is not used yet in this run."""
    used = st.session_state["_used_keys"]
    key, n = base, 1
    while key in used:
        n += 1
        key = f"{base}_{n}"
    used.add(key)
    return key


# ---------- Product photos ----------

def product_image_b64(rel_path):
    try:
        return load_image_base64(os.path.join(BASE_DIR, rel_path))
    except FileNotFoundError:
        return None


def shift_image(pid, step, count):
    key = f"img_idx_{pid}"
    st.session_state[key] = (st.session_state.get(key, 0) + step) % count


def show_gallery(p, base):
    images = p.get("images", [])
    if not images:
        st.markdown(
            f"<div style='font-size:60px;text-align:center'>{p['emoji']}</div>",
            unsafe_allow_html=True,
        )
        return

    idx = st.session_state.get(f"img_idx_{p['id']}", 0) % len(images)
    data = product_image_b64(images[idx])
    if data:
        st.markdown(
            f'<div class="zoom-box"><img src="data:image/webp;base64,{data}" alt="{p["name"]}"></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(f"Image not found: {images[idx]}")

    if len(images) > 1:
        c1, c2, c3 = st.columns([1, 2, 1])
        c1.button("◀", key=unique_key(f"prev_{base}"),
                  on_click=shift_image, args=(p["id"], -1, len(images)))
        c2.caption(f"View {idx + 1} of {len(images)}")
        c3.button("▶", key=unique_key(f"next_{base}"),
                  on_click=shift_image, args=(p["id"], 1, len(images)))


# ---------- ML: content-based recommender ----------

@st.cache_resource
def item_vectors():
    """TF-IDF vector for every product, built from name, category and description."""
    docs = [f"{p['name']} {p['category']} {p['desc']}" for p in PRODUCTS]
    vectorizer = TfidfVectorizer(stop_words="english")
    return vectorizer.fit_transform(docs).toarray()


def record_interest(pid, action):
    weight = INTEREST_WEIGHTS[action]
    st.session_state.interest[pid] = st.session_state.interest.get(pid, 0) + weight
    cat = LOOKUP[pid]["category"]
    st.session_state.cat_interest[cat] = st.session_state.cat_interest.get(cat, 0) + weight


def category_share():
    total = sum(st.session_state.cat_interest.values())
    if not total:
        return {}
    return {c: v / total for c, v in st.session_state.cat_interest.items()}


def recommend(n=3):
    """Score unseen, in-stock products by similarity to the user's profile
    plus how much they like the product's category."""
    candidates = [
        p for p in PRODUCTS
        if st.session_state.stock[p["id"]] > 0 and p["id"] not in st.session_state.interest
    ]
    if not candidates:
        return [], ""

    shares = category_share()
    top_cat = max(shares, key=shares.get) if shares else None

    if not st.session_state.interest:
        ranked = sorted(candidates, key=lambda p: -p["rating"])
        return ranked[:n], "Top-rated picks. Wishlist or add items and I will learn your taste."

    vectors = item_vectors()
    profile = np.zeros(vectors.shape[1])
    for pid, weight in st.session_state.interest.items():
        profile += weight * vectors[IDX[pid]]
    sims = cosine_similarity(profile.reshape(1, -1), vectors)[0]

    scored = []
    for p in candidates:
        score = sims[IDX[p["id"]]] + 0.3 * shares.get(p["category"], 0) + 0.02 * p["rating"]
        scored.append((score, p))
    scored.sort(key=lambda x: -x[0])

    reason = f"Based on your interest in {top_cat}" if top_cat else "Based on your activity"
    return [p for _, p in scored[:n]], reason


def taste_summary():
    shares = category_share()
    if not shares:
        return "No interests recorded yet."
    ordered = sorted(shares.items(), key=lambda x: -x[1])
    return ", ".join(f"{c} ({round(s * 100)}%)" for c, s in ordered[:3])


# ---------- State helpers (also used as on_click callbacks) ----------

def qty_in_cart(pid):
    return sum(q for k, q in st.session_state.cart.items() if int(k.split("|")[0]) == pid)


def add_to_cart(pid, size):
    if qty_in_cart(pid) >= st.session_state.stock[pid]:
        return False
    key = f"{pid}|{size}"
    st.session_state.cart[key] = st.session_state.cart.get(key, 0) + 1
    return True


def add_cart_callback(pid, size):
    name = LOOKUP[pid]["name"]
    if add_to_cart(pid, size):
        record_interest(pid, "cart")
        st.toast(f"{name} ({size}) added to cart", icon="🛒")
    else:
        st.toast("Out of stock", icon="⚠️")


def change_qty(key, delta):
    pid = int(key.split("|")[0])
    new_qty = st.session_state.cart.get(key, 0) + delta
    if new_qty <= 0:
        st.session_state.cart.pop(key, None)
    elif qty_in_cart(pid) + delta <= st.session_state.stock[pid]:
        st.session_state.cart[key] = new_qty


def remove_line(key):
    st.session_state.cart.pop(key, None)


def toggle_wish(pid):
    if pid in st.session_state.wishlist:
        st.session_state.wishlist.remove(pid)
    else:
        st.session_state.wishlist.add(pid)
        record_interest(pid, "wishlist")


def on_category_change():
    cat = st.session_state.category
    if cat != "All":
        st.session_state.cat_interest[cat] = st.session_state.cat_interest.get(cat, 0) + INTEREST_WEIGHTS["category"]


def dismiss_guide():
    st.session_state.guide_seen = True


def clear_chat():
    st.session_state.chat = []


def cart_lines():
    lines = []
    for key, qty in st.session_state.cart.items():
        pid, size = key.split("|", 1)
        lines.append((key, LOOKUP[int(pid)], size, qty))
    return lines


def totals():
    subtotal = sum(p["price"] * qty for _, p, _, qty in cart_lines())
    discount = subtotal * COUPONS.get(st.session_state.coupon, 0) // 100
    after_discount = subtotal - discount
    delivery = 0 if subtotal == 0 or after_discount >= FREE_DELIVERY_ABOVE else DELIVERY_FEE
    return subtotal, discount, delivery, after_discount + delivery


# ---------- WhatsApp order ----------

def build_whatsapp_link(order_id, name, phone, address, lines, total):
    items = "\n".join(
        f"- {p['name']} ({size}) x{qty} = PKR {p['price'] * qty:,}"
        for _, p, size, qty in lines
    )
    text = (
        f"New order #{order_id}\n"
        f"Name: {name}\n"
        f"Phone: {phone}\n"
        f"Address: {address}\n\n"
        f"Items:\n{items}\n\n"
        f"Total: PKR {total:,}\n"
        f"Payment: Cash on Delivery"
    )
    return f"https://wa.me/{923497812430}?text={quote(text)}"


def place_order(name, phone, address, lines, total):
    for _, p, _, qty in lines:
        st.session_state.stock[p["id"]] -= qty
        record_interest(p["id"], "purchase")
    order_id = uuid.uuid4().hex[:6].upper()
    link = build_whatsapp_link(order_id, name, phone, address, lines, total)
    st.session_state.orders.append({"id": order_id, "name": name, "total": total})
    st.session_state.last_link = link
    st.session_state.last_order_id = order_id
    st.session_state.cart = {}
    st.session_state.coupon = None
    st.balloons()
    st.success(f"Order #{order_id} created. Tap the button below to send it on WhatsApp.")
    st.link_button("📲 Send order on WhatsApp", link)


# ---------- UI sections ----------

def show_metrics():
    cart_count = sum(q for _, _, _, q in cart_lines())
    c1, c2, c3 = st.columns(3)
    c1.metric("🛒 Cart items", cart_count)
    c2.metric("❤️ Wishlist", len(st.session_state.wishlist))
    c3.metric("📦 Orders", len(st.session_state.orders))


def show_filters():
    st.sidebar.header("🔎 Filters")
    search = st.sidebar.text_input("Search product", key="search_box", placeholder="e.g. white formal shirt")
    low, high = st.sidebar.slider("Price (PKR)", 500, 10000, (500, 10000), step=100, key="price_range")
    sort_by = st.sidebar.selectbox(
        "Sort by", ["Default", "Price: Low to High", "Price: High to Low", "Rating", "Name"], key="sort_by"
    )
    only_fav = st.sidebar.toggle("Wishlist only", value=False, key="only_fav")
    in_stock = st.sidebar.toggle("In stock only", value=False, key="in_stock")
    return {"search": search, "low": low, "high": high,
            "sort": sort_by, "only_fav": only_fav, "in_stock": in_stock}

def reset_filters():
    st.session_state.search_box = ""
    st.session_state.price_range = (500, 10000)
    st.session_state.sort_by = "Default"
    st.session_state.only_fav = False
    st.session_state.in_stock = False
    st.session_state.category = "All"


def is_filtered(category, f):
    return (
        category != "All"
        or bool(f["search"].strip())
        or (f["low"], f["high"]) != (500, 10000)
        or f["only_fav"]
        or f["in_stock"]
        or f["sort"] != "Default"
    )


def show_taste_chart():
    if st.session_state.cat_interest:
        st.sidebar.subheader("📊 Your taste")
        st.sidebar.bar_chart(pd.Series(st.session_state.cat_interest))


def filter_products(category, f):
    items = []
    for p in PRODUCTS:
        if category != "All" and p["category"] != category:
            continue
        if f["search"].lower() not in p["name"].lower():
            continue
        if not (f["low"] <= p["price"] <= f["high"]):
            continue
        if f["only_fav"] and p["id"] not in st.session_state.wishlist:
            continue
        if f["in_stock"] and st.session_state.stock[p["id"]] == 0:
            continue
        items.append(p)

    sorters = {
        "Price: Low to High": lambda p: p["price"],
        "Price: High to Low": lambda p: -p["price"],
        "Rating": lambda p: -p["rating"],
        "Name": lambda p: p["name"],
    }
    if f["sort"] in sorters:
        items.sort(key=sorters[f["sort"]])
    return items


def product_card(p, prefix="grid"):
    stock_left = st.session_state.stock[p["id"]]
    fav = p["id"] in st.session_state.wishlist
    base = f"{prefix}_{p['id']}"

    with st.container(border=True):
        show_gallery(p, base)

        st.markdown(f"**{p['name']}**")
        st.button(
            "❤️ Saved" if fav else "🤍 Add to wishlist",
            key=unique_key(f"fav_{base}"),
            on_click=toggle_wish,
            args=(p["id"],),
        )

        st.caption(f"{CATEGORIES[p['category']]} {p['category']}  ·  ⭐ {p['rating']}")
        st.write(p["desc"])
        size = st.selectbox("Size", p["sizes"], key=unique_key(f"size_{base}"))
        st.markdown(f"### PKR {p['price']:,}")

        if stock_left == 0:
            st.error("Out of stock")
        elif stock_left <= 3:
            st.warning(f"Only {stock_left} left!")
        else:
            st.success("In stock")

        st.button(
            "🛒 Add to cart",
            key=unique_key(f"add_{base}"),
            disabled=stock_left == 0,
            on_click=add_cart_callback,
            args=(p["id"], size),
        )


def show_recommendations():
    items, reason = recommend(3)
    st.subheader("⭐ Recommended for you")
    if not items:
        st.info("You have interacted with every available product. Explore the full catalog below.")
        return
    st.caption(reason)
    cols = st.columns(3)
    for i, p in enumerate(items):
        with cols[i]:
            product_card(p, prefix=f"rec{i}")
    st.divider()


def show_shop(filters):
    st.radio(
        "Category",
        ["All"] + list(CATEGORIES),
        horizontal=True,
        key="category",
        on_change=on_category_change,
        format_func=lambda c: "🛒 All" if c == "All" else f"{CATEGORIES[c]} {c}",
        label_visibility="collapsed",
    )
    category = st.session_state.category

    if not st.session_state.guide_seen:
        with st.container(border=True):
            st.write("👋 New here? Open the **📘 Guide** tab for a quick walkthrough.")
            st.button("Got it, hide this", on_click=dismiss_guide)

    items = filter_products(category, filters)

    if is_filtered(category, filters):
        # Search or filter active: results first, recommendations below
        heading = f'Results for "{filters["search"]}"' if filters["search"].strip() else "Results"
        st.subheader(f"{heading} ({len(items)})")
        st.button("✖ Clear all filters", on_click=reset_filters)

        if not items:
            st.warning("No products match your search or filters. Try a different word or clear the filters.")
        else:
            cols = st.columns(3)
            for i, p in enumerate(items):
                with cols[i % 3]:
                    product_card(p, prefix=f"grid{i}")

        with st.expander("⭐ Recommended for you"):
            show_recommendations()
    else:
        # Normal browsing: recommendations first, then the full catalog
        show_recommendations()
        st.caption(f"{len(items)} product(s) found")
        cols = st.columns(3)
        for i, p in enumerate(items):
            with cols[i % 3]:
                product_card(p, prefix=f"grid{i}")

    show_recommendations()

    items = filter_products(category, filters)
    st.caption(f"{len(items)} product(s) found")

    if not items:
        st.info("No products match your filters. Try changing them.")
        return

    cols = st.columns(3)
    for i, p in enumerate(items):
        with cols[i % 3]:
            product_card(p, prefix="grid")


def is_valid_phone(phone):
    phone = phone.strip().replace("-", "").replace(" ", "")
    return phone.isdigit() and len(phone) == 11 and phone.startswith("03")


def show_cart_tab():
    # Keep the latest WhatsApp link visible after a refresh or tab switch
    if st.session_state.last_link:
        st.success(f"Order #{st.session_state.last_order_id} is ready. Tap below to send it on WhatsApp.")
        st.link_button("📲 Send last order on WhatsApp", st.session_state.last_link)
        st.divider()

    lines = cart_lines()
    if not lines:
        st.info("Your cart is empty. Add products from the Shop tab.")
        return

    for key, p, size, qty in lines:
        c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
        c1.markdown(f"{p['emoji']} **{p['name']}** ({size})")
        c2.write(f"PKR {p['price'] * qty:,}")
        with c3:
            m, plus = st.columns(2)
            m.button("➖", key=f"minus_{key}", on_click=change_qty, args=(key, -1))
            plus.button("➕", key=f"plus_{key}", on_click=change_qty, args=(key, 1))
        c4.button("🗑️", key=f"del_{key}", on_click=remove_line, args=(key,))

    code = st.text_input("Coupon code (try EID20 or WELCOME10)").strip().upper()
    if code:
        if code in COUPONS:
            st.session_state.coupon = code
            st.success(f"Coupon {code} applied: {COUPONS[code]}% off")
        else:
            st.session_state.coupon = None
            st.error("This coupon is not valid")

    subtotal, discount, delivery, total = totals()
    st.write(f"Subtotal: PKR {subtotal:,}")
    if discount:
        st.write(f"Discount: - PKR {discount:,}")
    st.write(f"Delivery: {'Free 🎉' if delivery == 0 else f'PKR {delivery:,}'}")
    st.subheader(f"Total: PKR {total:,}")
    if delivery:
        remaining = FREE_DELIVERY_ABOVE - (subtotal - discount)
        st.caption(f"Add PKR {remaining:,} more for free delivery!")

    st.info("Payment: Cash on Delivery. Your order is sent to us on WhatsApp.")

    st.divider()
    with st.form("checkout"):
        st.subheader("📦 Delivery details")
        name = st.text_input("Full name")
        phone = st.text_input("Phone number (03XXXXXXXXX)")
        address = st.text_area("Address")
        submitted = st.form_submit_button("✅ Place order")

    if submitted:
        if not (name.strip() and address.strip()):
            st.error("Name and address are required")
        elif not is_valid_phone(phone):
            st.error("Phone number must be 11 digits and start with 03")
        else:
            place_order(name.strip(), phone.strip(), address.strip(), lines, total)


def show_ai():
    st.subheader("🤖 AI Stylist")
    st.caption("Ask for outfit ideas, gift suggestions or product advice. The stylist knows your taste and the current stock.")

    api_key = get_groq_key()
    if not api_key or Groq is None:
        st.warning("GROQ_API_KEY is not set or the 'groq' library is not installed.")
        return

    client = Groq(api_key=api_key)

    rec_items, _ = recommend(3)
    rec_text = ", ".join(p["name"] for p in rec_items) or "none"
    catalog = "\n".join(
        f"- {p['name']} ({p['category']}), PKR {p['price']}, stock {st.session_state.stock[p['id']]}: {p['desc']}"
        for p in PRODUCTS
    )
    system_prompt = (
        "You are a friendly AI stylist for a men's clothing and accessories store in Pakistan. "
        "Always reply in English. Keep answers under 80 words and recommend only products "
        "from the catalog below. Never recommend products with zero stock.\n"
        f"Customer taste profile (category share): {taste_summary()}.\n"
        f"Products the store currently recommends to this customer: {rec_text}.\n"
        f"Catalog:\n{catalog}"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    quick = None
    if c1.button("👔 Formal look"):
        quick = "What should I wear for a formal office meeting?"
    if c2.button("☀️ Summer outfit"):
        quick = "Suggest a summer outfit from the store."
    if c3.button("🎁 Gift idea"):
        quick = "Suggest a gift for a friend's birthday."
    if c4.button("💡 Recommend for me"):
        quick = "Based on my taste profile, which products should I buy and why?"
    c5.button("🗑️ Clear chat", on_click=clear_chat)

    # Input sits right under the buttons
    user_input = st.chat_input("Ask the stylist anything...") or quick
    if user_input:
        st.session_state.chat.append({"role": "user", "content": user_input})
        messages = [{"role": "system", "content": system_prompt}] + st.session_state.chat[-10:]
        with st.spinner("The stylist is thinking..."):
            try:
                resp = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=messages,
                    temperature=0.7,
                    max_tokens=700,
                )
                reply = resp.choices[0].message.content
            except Exception as e:
                reply = f"Error: {e}"
        st.session_state.chat.append({"role": "assistant", "content": reply})

    if not st.session_state.chat:
        st.info("Try: 'What should I wear to a wedding?' or press one of the buttons above.")
        return

    # Latest question and answer appear first, right below the input
    recent = st.session_state.chat[-8:]
    pairs = [recent[i:i + 2] for i in range(0, len(recent), 2)]
    for pair in reversed(pairs):
        for msg in pair:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])


def show_guide():
    st.subheader("📘 How to use the store")
    st.write("Follow these steps to find what you need and place your order in a few minutes.")

    steps = [
        ("1. Browse products",
         "Pick a category with the buttons at the top of the Shop tab. Choose 'All' to see everything. Use the ◀ ▶ arrows on a product photo to see more angles."),
        ("2. Filter and sort",
         "Use the sidebar to search by name, set a price range, sort the results, or show only wishlist or in-stock items."),
        ("3. Save favourites",
         "Click the 🤍 heart on any product to save it. Turn on 'Wishlist only' in the sidebar to see saved items."),
        ("4. Choose a size and add to cart",
         "Pick a size from the dropdown, then click 'Add to cart'. The total updates in the sidebar."),
        ("5. Apply a coupon",
         "Open 'Cart & Checkout' and type a coupon code. Try EID20 for 20% off or WELCOME10 for 10% off."),
        ("6. Place your order",
         "Enter your full name, an 11-digit phone number starting with 03, and your address, then click 'Place order'. Tap 'Send order on WhatsApp' and press Send in WhatsApp."),
        ("7. Ask the AI Stylist",
         "Open the 'AI Stylist' tab and ask anything, such as 'What should I wear to a wedding?'. You can also use the quick buttons."),
        ("8. Get personal recommendations",
         "The 'Recommended for you' section learns from your wishlist, cart, purchases and category choices. The more you use the store, the better the suggestions get."),
    ]
    for title, text in steps:
        with st.expander(title):
            st.write(text)

    st.info("Tip: Products with 3 or fewer items left are marked with a warning, so buy early if you like them.")


# ---------- Main layout ----------
st.markdown(CSS, unsafe_allow_html=True)
init_state()
st.session_state["_used_keys"] = set()   # reset widget keys at the start of every run
set_background(BACKGROUND_FILE)

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0;color:#ffffff">🛍️ Men's Store</h1>
      <p style="margin:4px 0 0 0;color:#ffffff">Perfumes, shirts, pants, shoes, watches and more, all in one place</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics_slot = st.container()
filters = show_filters()

tab_shop, tab_cart, tab_ai, tab_guide = st.tabs(
    ["🛍️ Shop", "🧾 Cart & Checkout", "🤖 AI Stylist", "📘 Guide"]
)
with tab_shop:
    show_shop(filters)
with tab_cart:
    show_cart_tab()
with tab_ai:
    show_ai()
with tab_guide:
    show_guide()

# Rendered last so counts, totals and recommendations reflect this run's changes
with metrics_slot:
    show_metrics()

st.sidebar.header("🧾 Cart summary")
if cart_lines():
    _, _, _, total_now = totals()
    st.sidebar.metric("Total (PKR)", f"{total_now:,}")
else:
    st.sidebar.write("Your cart is empty.")
show_taste_chart()
