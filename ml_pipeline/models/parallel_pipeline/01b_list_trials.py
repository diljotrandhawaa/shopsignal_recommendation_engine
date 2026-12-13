# Databricks notebook source
# MAGIC %md
# MAGIC # 01b List the trials for a round
# MAGIC Reads `als_trial_configs` for the given `round` and hands the trial IDs to the for_each step
# MAGIC (task value `trial_ids`). Trials that already have a finished results row for this split and round are
# MAGIC skipped, so a stopped round can be relaunched without redoing finished trials. Writes nothing.

# COMMAND ----------
import json, os, sys
sys.path.append(os.getcwd())
import als_parallel_lib as L
from pyspark.sql import functions as F

dbutils.widgets.text('split_id', L.CHRONO_SPLIT_ID)
dbutils.widgets.text('round', '')
split_id = dbutils.widgets.get('split_id'); round_label = dbutils.widgets.get('round')
if not L.ID_RE.fullmatch(round_label):
    raise ValueError('round label required')
configs = spark.table(L.CONFIGS_TABLE).where(F.col('round') == round_label)
rows = configs.select('trial_id').collect()
registered = [r.trial_id for r in rows]
if not registered:
    raise RuntimeError('No trials registered in %s for round %r' % (L.CONFIGS_TABLE, round_label))
if len(registered) != len(set(registered)):
    raise RuntimeError('Duplicate trial_id rows in %s for round %r' % (L.CONFIGS_TABLE, round_label))
summary = L.shared_table_names()['results_summary']
done = set()
if spark.catalog.tableExists(summary):
    done = {r.trial_id for r in spark.table(summary).where((F.col('split_id') == split_id) & (F.col('round') == round_label))
            .select('trial_id').collect()}
order = {r.trial_id: r.run_order for r in configs.select('trial_id', 'run_order').collect()}
todo = sorted((t for t in registered if t not in done), key=lambda t: (order[t], t))
dbutils.jobs.taskValues.set(key='trial_ids', value=todo)
result = {'round': round_label, 'split_id': split_id, 'registered': len(registered), 'already_done': len(done & set(registered)),
          'to_run': len(todo), 'first': todo[:5]}
print(json.dumps(result))
dbutils.notebook.exit(json.dumps(result))
