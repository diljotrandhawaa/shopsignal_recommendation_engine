-- Category labels for the same 67 demo products, taken from the Oct/Nov 2019 REES46 files.
-- Why: in the Jan-Mar 2020 files the category_code labels are scrambled (iPhones come back as
-- construction.tools.light, AirPods as sport.bicycle). Brand and price from 2020 look fine and are kept.
-- Change the two FROM lines if your 2019 table names differ. Download as CSV and send it back.
WITH ev AS (
  SELECT product_id, category_code FROM russia_ecomm.bronze.events_2019_oct
  UNION ALL SELECT product_id, category_code FROM russia_ecomm.bronze.events_2019_nov)
SELECT CAST(product_id AS BIGINT) AS product_id,
       mode(category_code)        AS category_code
FROM ev
WHERE category_code IS NOT NULL
  AND CAST(product_id AS BIGINT) IN (
  1002524,1002544,1002547,1003306,1003316,1004226,1004227,1004246,1004249,1004258,1004565,1004720,
  1004723,1004767,1004785,1004856,1004903,1005003,1005017,1005098,1005100,1005105,1005106,1005115,
  1005116,1005118,1005124,1005129,1005132,1005135,1005169,1005212,1307545,1801690,2900958,3700926,
  3701134,4100126,4100129,4100151,4100346,4803977,4804055,4804056,4804295,4804660,4804718,5100337,
  5100562,5100816,5100855,5801656,22700129,26300078,26300080,26300084,26300089,26300090,26300188,
  26300190,26400299,100022253,100023514,100058915,100068488,100086203,100148861)
GROUP BY CAST(product_id AS BIGINT)
ORDER BY product_id;
