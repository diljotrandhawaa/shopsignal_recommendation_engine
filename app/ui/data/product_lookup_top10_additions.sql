-- Added 2026-12-09 when the demo moved from top 7 to top 10: real REES46 details for the 32 products that
-- appear in the 25 demo customers' top-10 lists but were not yet in product_lookup.csv.
-- Same method as product_lookup_demo.sql (brand and median price, Jan-Mar 2020) and
-- category_fix_2019.sql (category from Oct/Nov 2019); results appended to product_lookup.csv.
-- Six products have no 2019 category; their category in product_names.json is illustrative.
WITH ev AS (
  SELECT product_id, category_code, brand, price FROM russia_ecomm.bronze.events_2020_jan
  UNION ALL SELECT product_id, category_code, brand, price FROM russia_ecomm.bronze.events_2020_feb
  UNION ALL SELECT product_id, category_code, brand, price FROM russia_ecomm.bronze.events_2020_mar)
SELECT CAST(product_id AS BIGINT) AS product_id, mode(category_code) AS category_code, mode(brand) AS brand,
       round(percentile_approx(CAST(price AS DOUBLE), 0.5), 2) AS price
FROM ev WHERE CAST(product_id AS BIGINT) IN (1002525,1002540,1003312,1003319,1004209,1004210,1004225,1004708,1004873,1004905,1005104,1005144,1005160,1005203,1307589,1801881,2500566,3300349,3600661,3601405,4100374,4803879,4803976,5100604,5100689,5100852,5300763,5801655,22700084,26300076,26300108,100170834)
GROUP BY CAST(product_id AS BIGINT) ORDER BY product_id;

WITH ev AS (
  SELECT product_id, category_code FROM russia_ecomm.bronze.events_2019_oct
  UNION ALL SELECT product_id, category_code FROM russia_ecomm.bronze.events_2019_nov)
SELECT CAST(product_id AS BIGINT) AS product_id, mode(category_code) AS category_code
FROM ev WHERE category_code IS NOT NULL AND CAST(product_id AS BIGINT) IN (1002525,1002540,1003312,1003319,1004209,1004210,1004225,1004708,1004873,1004905,1005104,1005144,1005160,1005203,1307589,1801881,2500566,3300349,3600661,3601405,4100374,4803879,4803976,5100604,5100689,5100852,5300763,5801655,22700084,26300076,26300108,100170834)
GROUP BY CAST(product_id AS BIGINT) ORDER BY product_id;
