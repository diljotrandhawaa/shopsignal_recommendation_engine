# shopsignal_recommendation_engine

ShopSignal turns e-commerce clickstream data (REES46: views, add-to-carts and purchases from a multi-category store)
into personalized product recommendations with implicit-feedback ALS on Databricks, and serves them through a Docker
API and a live demo UI. DATA226 project by Jessica Velo, Diljot Singh and Dhruvin Patel.

```
S3 (7 monthly CSVs)
  → data_pipeline   Bronze → Silver → Gold on Databricks / Unity Catalog          (Jessica Velo)
  → ml_pipeline     80/20 split → ALS training + tuning → batched Top-K → MLflow  (Diljot Singh)
  → app             MLflow model → Docker FastAPI service → Streamlit demo UI     (Dhruvin Patel)
```

## Repository

| Folder | What it contains | Details |
|---|---|---|
| `data_pipeline/` | Raw S3 load to Bronze, Silver events with dedup, Gold day filter and the Jan–Mar 2020 recurring-buyer cohort; Asset Bundle job, original notebooks, profiling, static tests | [data_pipeline/README.md](data_pipeline/README.md) |
| `ml_pipeline/` | Deterministic 80/20 random-event split, ALS training and evaluation logged to MLflow, 74-trial parallel tuning, five-model comparison, NumPy batched exact Top-K (replaces Spark's blocked `recommendForAllUsers`) | [ml_pipeline/README.md](ml_pipeline/README.md) |
| `app/` | MLflow hand-off, the recommendation API (FastAPI in Docker, `POST /recommend` with an API key) and the Streamlit demo UI | [app/README.md](app/README.md) |

## Key numbers

| | |
|---|---|
| Modeling cohort (`gold.events_jan_mar_recurring_buyers`) | 7,734,928 events · 39,898 customers · 194,756 products |
| Split | 80% train / 20% held out per event (hash, seed 226) |
| Served recipe | `trial18_reference`: event weights view 1 / cart 3 / purchase 10, recency half-lives 1 / 1 / 7 days, alpha 5, rank 20 |
| Result (any interaction, 39,849 held-out customers) | hit rate @10 = 0.8475 · hit rate @20 = 0.8922 · NDCG @20 = 0.3234 |
| Batched Top-K vs Spark (1,000 users) | 3.8 s vs 113.5 s (~29×) |

## Run it end to end

1. **Data** (Databricks): deploy and run the `raw_to_gold` bundle, see `data_pipeline/README.md`.
2. **Model** (Databricks): run `01_prepare_random_split.py` once, then the `train_eval_mlflow` bundle with
   `trial_ids='["trial18_reference"]'`, see `ml_pipeline/README.md`.
3. **API** (local, Docker):
   ```
   cd app/serving/shopsignal_recommendation_api
   python download_model.py          # pulls the MLflow model; needs a Databricks CLI profile
   copy .env.example .env            # set a long random API_KEY
   docker compose up -d --build      # http://127.0.0.1:8767
   ```
4. **UI** (local):
   ```
   cd app/ui
   pip install -r requirements.txt
   streamlit run app.py              # reads API_KEY server-side from the API's .env
   ```

Never commit `.env`, Databricks tokens, `.databrickscfg` or `app/ui/.streamlit/secrets.toml`. Model files and
the saved Docker image are not in git: `download_model.py` fetches the model and `docker compose` builds the image.

## Tests

| Part | Command |
|---|---|
| Data pipeline (static) | `python data_pipeline/pipelines/raw_to_gold/tests/test_pipeline_static.py` |
| ML pipeline | `python ml_pipeline/pipelines/train_eval_mlflow/tests/test_static.py` · `python -m unittest discover -s ml_pipeline/models/batched_als_recommendations -p "test_*.py"` · `python ml_pipeline/models/parallel_pipeline/tests/test_lib.py` |
| API | `pytest` in `app/serving/shopsignal_recommendation_api` (needs the downloaded model) |
