# Databricks notebook source
# Deduplicate Silver events. Transformation only - nothing is written.
#
# A repeat is only ever compared with the previous event of the SAME user, SAME product and SAME event type.
# Different products, or different event types, are never compared with each other.
#
#   views           -> remove a view if it comes within 5 seconds of the previous view
#   carts/purchases -> remove a cart or purchase if it comes within 10 seconds of the previous one

from pyspark.sql import functions as F
from pyspark.sql.window import Window

events = spark.table("customer_behavior_data.silver.events")

# "Previous event" = the event just before this one for the same user, product and event type.
same_user_product_type = Window.partitionBy("user_id", "product_id", "event_type").orderBy("event_time")


# COMMAND ----------
# Views: keep a view if it is the user's first view of that product,
# or if more than 5 seconds have passed since their previous view of it.

views = events.filter(F.col("event_type") == "view")

views = views.withColumn("prev_time", F.lag("event_time").over(same_user_product_type))
views = views.withColumn("seconds_since_prev", F.unix_timestamp("event_time") - F.unix_timestamp("prev_time"))

views_dedup = views.filter(
    F.col("prev_time").isNull() | (F.col("seconds_since_prev") > 5)
)

views_dedup = views_dedup.drop("prev_time", "seconds_since_prev")


# COMMAND ----------
# Carts and purchases: keep the event if it is the first cart (or purchase) of that product by the user,
# or if more than 10 seconds have passed since their previous cart (or purchase) of it.

carts_purchases = events.filter(F.col("event_type").isin("cart", "purchase"))

carts_purchases = carts_purchases.withColumn("prev_time", F.lag("event_time").over(same_user_product_type))
carts_purchases = carts_purchases.withColumn("seconds_since_prev", F.unix_timestamp("event_time") - F.unix_timestamp("prev_time"))

carts_purchases_dedup = carts_purchases.filter(
    F.col("prev_time").isNull() | (F.col("seconds_since_prev") > 10)
)

carts_purchases_dedup = carts_purchases_dedup.drop("prev_time", "seconds_since_prev")


# COMMAND ----------
# Put the two parts back together into one deduplicated table.

events_dedup = views_dedup.unionByName(carts_purchases_dedup)


# COMMAND ----------
# Save as a new Silver Delta table. mode("error") refuses to overwrite if the table already exists.

events_dedup.write.format("delta").mode("error").saveAsTable("customer_behavior_data.silver.events_dedup")
