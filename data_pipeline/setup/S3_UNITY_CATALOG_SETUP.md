# S3 and Unity Catalog access (names only)

No keys, account numbers, role ARNs or workspace IDs are recorded here. Use your own values.

| Piece | Our name | Purpose |
|---|---|---|
| S3 bucket / prefix | `s3://rees-46-ecommerce-activity/raw/` | Seven monthly files `2019-Oct.csv.gz` … `2020-Apr.csv.gz` |
| AWS IAM role | `databricks-uc-<workspace-id>-customer-behavior-data-location` | Role that Unity Catalog assumes to read the bucket |
| UC storage credential | same name as the IAM role | Wraps the IAM role inside Unity Catalog |
| UC external location | `customer-behavior-data-location` → `s3://rees-46-ecommerce-activity/` | Grants Spark read access to the raw prefix |
| Catalog | `customer_behavior_data` | Schemas `bronze`, `silver`, `gold` (plus `ml` for model work) |
| Volume (reports) | `/Volumes/customer_behavior_data/default/customer_behavior_data/` | Profiling and Silver load reports |

Steps for a new workspace:

1. Upload the seven files to an S3 prefix you own (or to a Unity Catalog volume, which needs no IAM setup).
2. In Databricks *Catalog → External data*, create a storage credential with the AWS IAM role flow
   (Databricks generates the trust policy; paste it into the role in AWS).
3. Create an external location pointing at the bucket with that credential and grant `READ FILES` to the users or
   service principal that run the job.
4. Create (or pick) a catalog you can write to and set `catalog` / `source_path` in
   `pipelines/raw_to_gold/pipeline_config.py` or as bundle variables.

Bronze tables are managed Delta tables; the job never writes to the raw S3 prefix.
