# UI: ShopSignal live demo (Streamlit), by Dhruvin Patel

A small shop that drives the ShopSignal-ALS recommendation API (`../serving/shopsignal_recommendation_api`).

Flow: pick one of 25 real customers (5×5 avatar grid) → open products (**view**) → drag them into the cart (**cart**) →
place the order (**purchase**) → **Generate my top 10 recommendations** from the model API → scorecard against the
customer's held-out test events.

Events use the silver-table schema (`user_id, product_id, event_type, event_time`, plus `session_id`). They appear in the
sidebar, as a JSON download and in `session_logs/*.jsonl` (git-ignored). Removing an item from the cart is not an event.

## Run

1. Start the API (see `../README.md`): `docker compose up -d` in `../serving/shopsignal_recommendation_api`, with its `.env`.
2. From this folder:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

The UI reads `API_KEY` from `../serving/shopsignal_recommendation_api/.env` and calls `http://127.0.0.1:8767/recommend`.
The key stays on the Streamlit server and is never sent to the browser. To change either, copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (git-ignored). The sidebar shows
"ShopSignal-ALS model API ready" when `/health` is green. With no key found the UI runs in **MOCK mode** (yellow banner,
fake results); never present mock output as model results.

## Files

| Path | What it does |
|---|---|
| `app.py` | Streamlit app: customer grid, shop, checkout, recommendations, held-out scorecard, event log |
| `storefront/index.html` | Custom Streamlit component: product list, drag-to-cart, cart and checkout (plain HTML/JS, no build) |
| `api_client.py` | Calls `POST /recommend` with the `X-API-Key` header; keeps the raw response for the "Raw model API response" panel |
| `evaluation.py` | Scores the live top-10 against the customer's held-out events with the project's `user_metrics` logic |
| `catalog.py` | Loads REES46 product details (brand, category, price) |
| `Show-ModelRecs.ps1` | Terminal proof: `.\Show-ModelRecs.ps1 -UserId 515119693` prints model_id and ranked product IDs and scores (key never printed) |
| `data/demo_users.csv` | 25 customers taken from the deployed model's own user list |
| `data/demo_products.json` | The 12 storefront products (real product IDs; listing copy is illustrative) |
| `data/product_lookup.csv` | REES46 brand and median price (Jan–Mar 2020) and category (Oct/Nov 2019; the 2020 labels are scrambled) for 99 products: the 12 storefront items and every product in the 25 customers' top-10 lists |
| `data/product_names.json` | **Illustrative display names** chosen to fit each product's brand, category and price (REES46 has no product names) |
| `data/demo_holdout_targets.csv`, `data/demo_train_history.csv` | Held-out targets and training history for the 25 customers, from `russia_ecomm.ml.als_random_event_seed226_tf80_v1_*` |
| `data/model_metrics.json` | ShopSignal-ALS averages at K=10 over all held-out customers (five-model comparison, MLflow run `ffc3d7ce…`) |
| `data/*.sql` | The read-only Databricks queries used to export the product details |

## What is real and what is illustrative

Real: customer IDs, product IDs, the ranking and scores (live model output), brand, category and price (REES46), and the
held-out evaluation. Illustrative: product display names, listing bullets and descriptions, avatars.
