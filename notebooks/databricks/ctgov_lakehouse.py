# Databricks notebook source
# MAGIC %md
# MAGIC # 460,000 clinical trials: a lakehouse EDA
# MAGIC
# MAGIC Every interventional study on [ClinicalTrials.gov](https://clinicaltrials.gov), pulled through the
# MAGIC API v2 by this repo's own parser, landed as Delta tables in Unity Catalog and explored with Spark
# MAGIC SQL. The notebook ends with a Spark ML model that predicts, from what is known at registration,
# MAGIC which trials will be stopped early, tracked in MLflow.
# MAGIC
# MAGIC ```
# MAGIC  ClinicalTrials.gov API v2 ──> clinicaltrials_parser (this repo) ──> build_dataset.py ──> snapshot/
# MAGIC                                                                                            │
# MAGIC  this notebook:  Unity Catalog volume ──> bronze ──> silver (+ trial-area bridge) ──> gold marts
# MAGIC                  ──> Spark SQL + Plotly ──> Spark ML pipeline ──> MLflow run
# MAGIC ```
# MAGIC
# MAGIC **Why a committed snapshot?** Free Edition serverless compute can only reach a short list of trusted
# MAGIC domains, and clinicaltrials.gov is not on it. `export_snapshot.py` writes a 14 MB Parquet file of
# MAGIC registry fields. Sponsor names are kept only for companies, because other sponsors include
# MAGIC individual investigators listed under their own names.
# MAGIC
# MAGIC **Sections**
# MAGIC 1. Bronze: copy the snapshot into a Unity Catalog volume and read it with Spark
# MAGIC 2. Silver: typed trials, derived fields, a stop-reason classifier, a trial-to-disease bridge table
# MAGIC 3. The registry over time: growth, sponsors, and the laws that shaped it
# MAGIC 4. Three traps in the outcome data (late registration, UNKNOWN status, censoring)
# MAGIC 5. What gets stopped, and why
# MAGIC 6. Design: phases, blinding, eligibility, sites
# MAGIC 7. Diseases and sponsors
# MAGIC 8. Predicting early stopping with Spark ML and MLflow
# MAGIC 9. Delta engineering: change data feed, MERGE of a registry refresh, RESTORE
# MAGIC 10. Takeaways
# MAGIC
# MAGIC Run on **Serverless** compute (not a SQL warehouse).

# COMMAND ----------

# MAGIC %pip install -q "plotly>=5.22" "scipy>=1.11" "mlflow-skinny[databricks]>=2.16"

# COMMAND ----------

try:
    dbutils.library.restartPython()  # noqa: F821  (Databricks only)
except NameError:
    pass

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

import json
import os
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ON_DATABRICKS = "dbutils" in globals()

if ON_DATABRICKS:
    dbutils.widgets.text("catalog", "workspace", "Catalog")  # noqa: F821
    dbutils.widgets.text("schema", "ctgov", "Schema")  # noqa: F821
    dbutils.widgets.dropdown("write_delta", "yes", ["yes", "no"], "Write Delta tables")  # noqa: F821
    dbutils.widgets.dropdown("train_model", "yes", ["yes", "no"], "Train the Spark ML model")  # noqa: F821
    W = {k: dbutils.widgets.get(k) for k in ["catalog", "schema", "write_delta", "train_model"]}  # noqa: F821
else:
    W = {"catalog": "workspace", "schema": "ctgov", "write_delta": "no", "train_model": "yes"}
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[4]").appName("ctgov_lakehouse")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "6g")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())

from pyspark.sql import DataFrame as SparkDF  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

CATALOG, SCHEMA = W["catalog"], W["schema"]
WRITE_DELTA = W["write_delta"] == "yes" and ON_DATABRICKS
TRAIN_MODEL = W["train_model"] == "yes"
if WRITE_DELTA:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA} COMMENT 'ClinicalTrials.gov interventional studies'")

TABLES: set[str] = set()


def N(name: str) -> str:
    """Full name of a notebook table: catalog.schema.name for Delta, else the session view name."""
    return f"{CATALOG}.{SCHEMA}.{name}" if WRITE_DELTA else name


def sql(q: str) -> SparkDF:
    """Spark SQL with {table} placeholders filled in from the tables this notebook created."""
    return spark.sql(q.format(**{t: N(t) for t in TABLES}))


def land(sdf: SparkDF, name: str, comment: str, cluster_by: list[str] | None = None) -> SparkDF:
    """Write a Spark DataFrame as a Delta table (with comment and liquid clustering) or a session view."""
    TABLES.add(name)
    if WRITE_DELTA:
        w = sdf.write.mode("overwrite").option("overwriteSchema", "true")
        if cluster_by:
            w = w.clusterBy(*cluster_by)
        w.saveAsTable(N(name))
        spark.sql(f"COMMENT ON TABLE {N(name)} IS '{comment}'")
    elif ON_DATABRICKS:
        sdf.createOrReplaceTempView(name)
    else:
        sdf.cache().createOrReplaceTempView(name)  # local Spark only; serverless has no DataFrame cache
    return spark.table(N(name))


# ---- chart theme: the same palette as the other pipeline notebooks ----
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_SCALE = [[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)]
NEG, NEUTRAL, POS = "#e34948", "#a8a69e", "#2a78d6"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
STATUS_COLOR = {"completed": POS, "stopped": NEG, "ongoing": PALETTE[2], "unknown": NEUTRAL}
SPONSOR_LABEL = {"INDUSTRY": "Industry", "OTHER": "Universities and hospitals", "NIH": "NIH",
                 "OTHER_GOV": "Other government", "FED": "Other US federal", "NETWORK": "Research networks"}

_axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=MUTED),
             title=dict(font=dict(color=INK2)))
pio.templates["pipelines"] = go.layout.Template(layout=dict(
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=13),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=PALETTE, xaxis=_axis, yaxis=_axis,
    hovermode="closest", title=dict(font=dict(size=17), x=0, xanchor="left"),
    legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top", title=None),
    margin=dict(l=60, r=30, t=80, b=50), hoverlabel=dict(bgcolor="white", font=dict(color=INK))))
pio.templates.default = "pipelines"


def show(fig, height=480, subtitle=None):
    if subtitle:
        t = fig.layout.title.text or ""
        fig.update_layout(title=dict(text=f"{t}<br><span style='font-size:12px;color:{INK2}'>{subtitle}</span>"),
                          margin=dict(t=105))
    fig.update_layout(height=height, legend_title_text="")
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.show()


def html(s: str):
    if ON_DATABRICKS:
        displayHTML(s)  # noqa: F821
    else:
        from IPython.display import HTML, display as _d
        _d(HTML(s))


def table(df, n=50):
    if isinstance(df, SparkDF):
        df = df.limit(n).toPandas()
    if ON_DATABRICKS:
        display(df.head(n))  # noqa: F821
    else:
        print(df.head(n).to_string())


def tiles(items):
    """Row of stat tiles: [(label, value, note), ...]."""
    cells = "".join(
        f"<div style='flex:1;min-width:150px;padding:14px 16px;border:1px solid rgba(11,11,11,.10);"
        f"border-radius:10px;background:{SURFACE}'><div style='font-size:12px;color:{INK2}'>{label}</div>"
        f"<div style='font-size:28px;font-weight:600;color:{INK};margin-top:2px'>{value}</div>"
        f"<div style='font-size:12px;color:{MUTED};margin-top:2px'>{note}</div></div>"
        for label, value, note in items)
    html(f"<div style='display:flex;flex-wrap:wrap;gap:12px;font-family:system-ui,sans-serif'>{cells}</div>")


# ---- Tufte sparkline tables: word-sized lines inside a table, numbers beside them ----
GLANCE_CSS = (
    "<style>.gl{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:13px;color:" + INK + ";"
    "border-collapse:collapse;font-variant-numeric:tabular-nums;margin:4px 0 12px}"
    ".gl th{font-weight:600;color:" + INK2 + ";text-align:right;padding:4px 0 4px 18px;"
    "border-bottom:1px solid " + AXIS + "}"
    ".gl td{text-align:right;padding:3px 0 3px 18px;vertical-align:middle}"
    ".gl th:first-child,.gl td:first-child{text-align:left;padding-left:0}"
    ".gl td.sp{padding-left:14px}.gl .mut{color:" + MUTED + "}"
    ".gl tr.grp td{padding-top:10px;font-weight:600;color:" + INK2 + ";text-align:left}"
    ".glcap{font-family:system-ui,sans-serif;font-size:12px;color:" + INK2 + ";margin:0 0 4px}</style>")


def spark_svg(values, w=130, h=22, color=MUTED, accent=None):
    """A sparkline: the series as a thin line, the middle half of its values as a faint band (the
    'normal range'), and the latest value as a dot. No axes: the table cells beside it carry the numbers."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return ""
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or 1.0

    def y(val):
        return h - 2.5 - (val - lo) / span * (h - 5)

    xs = np.linspace(1.5, w - 3.5, len(v))
    q1, q3 = np.percentile(v, [25, 75])
    pts = " ".join(f"{a:.1f},{y(b):.1f}" for a, b in zip(xs, v))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="vertical-align:middle">'
            f'<rect x="0" y="{y(q3):.1f}" width="{w}" height="{max(y(q1) - y(q3), 0.5):.1f}" '
            f'fill="{GRID}" opacity="0.7"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.2" stroke-linejoin="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{y(v[-1]):.1f}" r="2.3" fill="{accent or PALETTE[0]}"/></svg>')


def glance(headers, rows, caption=None):
    """Render a sparkline table. rows: lists of cell HTML; a row given as a plain string is a group label."""
    body = "".join(f'<tr class="grp"><td colspan="{len(headers)}">{r}</td></tr>' if isinstance(r, str)
                   else "<tr>" + "".join(f'<td class="sp">{c}</td>' if str(c).startswith("<svg") else f"<td>{c}</td>"
                                         for c in r) + "</tr>" for r in rows)
    cap = f'<div class="glcap">{caption}</div>' if caption else ""
    html(GLANCE_CSS + cap + '<table class="gl"><tr>' + "".join(f"<th>{x}</th>" for x in headers) + "</tr>"
         + body + "</table>")


def pct_cell(x, digits=0):
    """A signed percent change in text ink: the sign carries direction, so color is not needed."""
    return "&ndash;" if x is None or not np.isfinite(x) else f"{x:+.{digits}%}"


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion; works on numpy arrays."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def snapshot_dir() -> str:
    for p in (os.environ.get("CTGOV_SNAPSHOT_DIR", ""), "snapshot", os.path.join("notebooks", "databricks", "snapshot")):
        if p and os.path.exists(os.path.join(p, "snapshot_meta.json")):
            return os.path.abspath(p)
    raise FileNotFoundError("snapshot/ not found: open this notebook from the ClinicalTrialsGovParser Git folder")


SNAP = snapshot_dir()
with open(os.path.join(SNAP, "snapshot_meta.json"), encoding="utf-8") as f:
    SNAP_META = json.load(f)
print(f"spark {spark.version} | Delta writes: {WRITE_DELTA} | target: {CATALOG}.{SCHEMA} | "
      f"snapshot: {SNAP_META['rows']:,} trials, source pulled {SNAP_META['source_file_mtime'][:10]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Bronze: snapshot to volume to Delta
# MAGIC With Delta writes on, the Parquet file is copied into a Unity Catalog **volume** (governed file
# MAGIC storage) and read by Spark from there, the way a raw drop from an upstream system would arrive.
# MAGIC Bronze adds lineage columns and keeps every source column untouched.

# COMMAND ----------

LOADED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")
t0 = time.time()
if WRITE_DELTA:
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw COMMENT 'Raw file drops for the ctgov schema'")
    vol_path = f"/Volumes/{CATALOG}/{SCHEMA}/raw/trials_{SNAP_META['source_file_mtime'][:10]}.parquet"
    shutil.copyfile(os.path.join(SNAP, "trials.parquet"), vol_path)
    raw = spark.read.parquet(vol_path)
    source = vol_path
elif ON_DATABRICKS:
    raw = spark.createDataFrame(pd.read_parquet(os.path.join(SNAP, "trials.parquet")))
    source = "snapshot/trials.parquet"
else:
    raw = spark.read.parquet(os.path.join(SNAP, "trials.parquet"))
    source = "snapshot/trials.parquet"
bronze = land(raw.withColumn("_source_file", F.lit(source)).withColumn("_loaded_at", F.lit(LOADED_AT)),
              "bronze_trials", "ClinicalTrials.gov interventional studies, raw snapshot columns")
print(f"bronze_trials: {bronze.count():,} rows x {len(bronze.columns)} columns from {source} in {time.time() - t0:.1f}s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Silver: one clean row per trial
# MAGIC Derived fields, each defined once here so every chart below agrees:
# MAGIC - `status_group`: completed, stopped (terminated, withdrawn, suspended), ongoing, or unknown.
# MAGIC   UNKNOWN is the registry's label for a trial whose sponsor stopped updating it past its end date.
# MAGIC - `phase_group`: combined phases (1/2, 2/3) kept as their own group; "not applicable" covers device
# MAGIC   and behavioural studies, which have no drug phase.
# MAGIC - `stop_reason`: the free-text "why stopped" field sorted into nine causes by ordered regular
# MAGIC   expressions (first match wins, so "slow enrollment due to COVID" counts as COVID).
# MAGIC - `end_date` and `duration_months`: start to primary completion. For a stopped trial, that is
# MAGIC   when it stopped.

# COMMAND ----------

STOP_RULES = [
    ("COVID-19", r"covid|pandemic|sars-cov|coronavirus"),
    ("Safety", r"safety|adverse|toxicit|side effect|death"),
    ("Efficacy or futility", r"efficacy|futil|interim analys|lack of (benefit|effect)|ineffective|primary (end ?point|outcome)|not meet"),
    ("Enrollment", r"enrol|accru|recruit|inclusion|participants|insufficient (number|patients)|low (number|inclusion)|slow"),
    ("Funding", r"fund|financ|budget|grant|money"),
    ("Business decision", r"business|sponsor decision|sponsor decided|sponsor.s decision|strategic|company|portfolio|commercial|management|priorit|development (program|halted|discontinued)"),
    ("Drug or device supply", r"supply|unavailab|not available|manufactur|study drug|investigational product"),
    ("Staff left", r"investigator|\bpi\b|staff|left the|moved|relocat|retire|personnel"),
    ("Regulatory or ethics", r"regulat|\bfda\b|\birb\b|ethic|approval|\breb\b"),
]
stop_case = "CASE WHEN why_stopped IS NULL THEN NULL " + " ".join(
    f"WHEN lower(why_stopped) RLIKE '{pat}' THEN '{label}'" for label, pat in STOP_RULES) + " ELSE 'Other or unclear' END"

silver = land(sql(f"""
    SELECT nct_id, overall_status,
           CASE WHEN overall_status = 'COMPLETED' THEN 'completed'
                WHEN overall_status IN ('TERMINATED', 'WITHDRAWN', 'SUSPENDED') THEN 'stopped'
                WHEN overall_status = 'UNKNOWN' THEN 'unknown' ELSE 'ongoing' END AS status_group,
           CASE phase WHEN 'EARLY_PHASE1' THEN 'Early phase 1' WHEN 'PHASE1' THEN 'Phase 1'
                      WHEN 'PHASE1+PHASE2' THEN 'Phase 1/2' WHEN 'PHASE2' THEN 'Phase 2'
                      WHEN 'PHASE2+PHASE3' THEN 'Phase 2/3' WHEN 'PHASE3' THEN 'Phase 3'
                      WHEN 'PHASE4' THEN 'Phase 4' ELSE 'Not applicable' END AS phase_group,
           why_stopped, {stop_case} AS stop_reason,
           first_submit_date, start_date, primary_completion_date, completion_date,
           coalesce(primary_completion_date, completion_date) AS end_date,
           CAST(months_between(primary_completion_date, start_date) AS DOUBLE) AS duration_months,
           CAST(reg_year AS INT) AS reg_year, CAST(start_year AS INT) AS start_year, reg_lag_days,
           sponsor_class, sponsor_name AS industry_sponsor, responsible_party, n_collaborators, collab_industry,
           has_dmc, fda_drug, fda_device, allocation, intervention_model, primary_purpose, masking,
           n_arms, n_interventions, has_placebo_arm, n_primary_outcomes, n_secondary_outcomes, elig_chars,
           sex, healthy_volunteers, min_age_years, max_age_years, n_conditions,
           site_n, site_n_countries, site_us, reg_after_end,
           {", ".join(c for c in bronze.columns if c.startswith("itype_") or c.startswith("mesh_"))}
    FROM {{bronze_trials}}
"""), "silver_trials", "One row per interventional trial, typed, with status group and stop-reason category",
    ["reg_year", "sponsor_class"])

MESH = [c for c in silver.columns if c.startswith("mesh_")]
AREA_LABEL = {c: c[5:].replace("_", " ").capitalize().replace("Hiv", "HIV").replace("Covid 19", "COVID-19")
              for c in MESH}
stack_args = ", ".join(f"'{AREA_LABEL[c]}', {c}" for c in MESH)
land(sql(f"""
    SELECT nct_id, area FROM (
        SELECT nct_id, stack({len(MESH)}, {stack_args}) AS (area, flag) FROM {{silver_trials}}
    ) WHERE flag
"""), "silver_trial_area", "Bridge table: one row per (trial, MeSH disease area); a trial can have several",
    ["area"])

if WRITE_DELTA:
    spark.sql(f"ALTER TABLE {N('silver_trials')} ALTER COLUMN nct_id SET NOT NULL")
    spark.sql(f"ALTER TABLE {N('silver_trials')} DROP CONSTRAINT IF EXISTS valid_nct_id")
    spark.sql(f"ALTER TABLE {N('silver_trials')} ADD CONSTRAINT valid_nct_id CHECK (nct_id RLIKE '^NCT[0-9]{{8}}$')")
    spark.sql(f"ALTER TABLE {N('silver_trials')} ALTER COLUMN stop_reason COMMENT "
              "'why_stopped free text sorted into 9 causes by ordered regular expressions (first match wins)'")

gates = sql("""
    SELECT 'duplicate nct_id' AS gate, COUNT(*) - COUNT(DISTINCT nct_id) AS failures, 'fail' AS action FROM {silver_trials}
    UNION ALL SELECT 'malformed nct_id', COUNT_IF(NOT nct_id RLIKE '^NCT[0-9]{{8}}$'), 'fail' FROM {silver_trials}
    UNION ALL SELECT 'registered in the future', COUNT_IF(first_submit_date > current_date()), 'fail' FROM {silver_trials}
    UNION ALL SELECT 'primary completion before start', COUNT_IF(primary_completion_date < start_date), 'report' FROM {silver_trials}
    UNION ALL SELECT 'start before 1980', COUNT_IF(start_date < DATE'1980-01-01'), 'report' FROM {silver_trials}
    UNION ALL SELECT 'stopped with no reason given', COUNT_IF(overall_status = 'TERMINATED' AND why_stopped IS NULL), 'report' FROM {silver_trials}
""").toPandas()
table(gates)
hard = gates[(gates["action"] == "fail") & (gates["failures"] > 0)]
assert hard.empty, f"silver gates failed:\n{hard.to_string()}"
print("hard gates passed; 'report' rows are registry data-entry problems, kept and noted rather than dropped")

# COMMAND ----------

tot = sql("""
    SELECT COUNT(*) AS n, COUNT_IF(status_group = 'completed') AS completed, COUNT_IF(overall_status = 'TERMINATED') AS terminated,
           COUNT_IF(status_group = 'ongoing') AS ongoing, COUNT_IF(status_group = 'unknown') AS unknown,
           MIN(reg_year) AS first_year, MAX(first_submit_date) AS last_reg, COUNT(DISTINCT industry_sponsor) AS companies
    FROM {silver_trials}
""").first()
tiles([
    ("Interventional trials", f"{tot['n']:,}", f"registered {tot['first_year']} to {tot['last_reg']:%b %Y}"),
    ("Completed", f"{tot['completed'] / tot['n']:.0%}", f"{tot['completed']:,} trials"),
    ("Terminated early", f"{tot['terminated']:,}", f"{tot['terminated'] / (tot['terminated'] + tot['completed']):.0%} of trials that finished either way"),
    ("Still running", f"{tot['ongoing']:,}", "recruiting or active"),
    ("Status UNKNOWN", f"{tot['unknown'] / tot['n']:.0%}", "sponsor stopped updating"),
    ("Industry sponsors", f"{tot['companies']:,}", "distinct companies"),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The registry over time
# MAGIC Registration jumped twice because of rules, not science: in 2005 medical journals began refusing
# MAGIC to publish unregistered trials (ICMJE), and in 2007 US law (FDAAA 801) made registration mandatory
# MAGIC for most drug and device trials. Universities and hospitals now register more trials than industry.

# COMMAND ----------

by_year = sql("""
    SELECT reg_year, CASE WHEN sponsor_class IN ('INDUSTRY', 'OTHER', 'NIH', 'OTHER_GOV', 'FED', 'NETWORK')
                          THEN sponsor_class ELSE 'OTHER' END AS sponsor_class, COUNT(*) AS trials
    FROM {silver_trials} WHERE reg_year BETWEEN 2000 AND 2025 GROUP BY 1, 2 ORDER BY 1
""").toPandas()
by_year["sponsor"] = by_year["sponsor_class"].map(SPONSOR_LABEL)
fig = px.area(by_year, x="reg_year", y="trials", color="sponsor",
              category_orders={"sponsor": [SPONSOR_LABEL[k] for k in ["OTHER", "INDUSTRY", "NIH", "OTHER_GOV", "FED", "NETWORK"]]},
              labels={"reg_year": "year registered", "trials": "trials registered"})
for yr, txt, ypos in [(2005, "2005: journals require registration", 1.0), (2007, "2007: US law requires it", 0.92)]:
    fig.add_vline(x=yr, line=dict(color=AXIS, dash="dot"))
    fig.add_annotation(x=yr, y=ypos, yref="paper", text=txt, showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=11, color=INK2), xshift=4, bgcolor=SURFACE)
fig.update_layout(title="Trials registered per year, by who sponsors them", hovermode="x unified")
show(fig, height=460, subtitle="2026 is a partial year and left out.")

# COMMAND ----------

# A stacked area makes every band but the bottom one hard to read, because each sits on a moving floor.
# The same counts as a sparkline table give every sponsor its own baseline.
yr_wide = by_year.pivot_table(index="reg_year", columns="sponsor", values="trials", aggfunc="sum").fillna(0)
yr_wide["All sponsors"] = yr_wide.sum(axis=1)
last_yr = yr_wide.index.max()
rows_ = []
by_size = yr_wide.drop(columns="All sponsors").loc[last_yr].sort_values(ascending=False).index
for sp_ in ["All sponsors", *by_size]:
    s = yr_wide[sp_]
    rows_.append([sp_ if sp_ != "All sponsors" else "<b>All sponsors</b>", spark_svg(s.values),
                  f"{s.loc[last_yr]:,.0f}",
                  f"{s.loc[last_yr] / yr_wide.loc[last_yr, 'All sponsors']:.1%}",
                  pct_cell(s.loc[last_yr] / s.loc[2015] - 1) if s.loc[2015] else "&ndash;", f"{s.idxmax()}"])
glance(["Sponsor", f"Registrations per year, {yr_wide.index.min()} to {last_yr}", f"{last_yr}", "Share",
        "vs 2015", "Peak year"], rows_, caption="Interventional trials by year registered.")

# COMMAND ----------

ind = sql("""
    SELECT reg_year, AVG(CAST(sponsor_class = 'INDUSTRY' AS INT)) AS industry_share,
           AVG(CAST(site_us AS INT)) AS us_share, AVG(CAST(site_n_countries > 1 AS INT)) AS multinational_share
    FROM {silver_trials} WHERE reg_year BETWEEN 2000 AND 2025 GROUP BY reg_year ORDER BY reg_year
""").toPandas()
fig = go.Figure()
for col, name, c in [("industry_share", "industry-sponsored", PALETTE[1]), ("us_share", "has a US site", PALETTE[0]),
                     ("multinational_share", "sites in 2+ countries", PALETTE[2])]:
    fig.add_scatter(x=ind["reg_year"], y=ind[col], name=name, line_color=c,
                    hovertemplate="%{x}: %{y:.0%}<extra>" + name + "</extra>")
fig.update_yaxes(tickformat=".0%", range=[0, 1])
fig.update_layout(title="The registry has become less American and less industry-led")
show(fig, height=420, subtitle="Share of each year's registrations.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Three traps in the outcome data
# MAGIC Before computing any stop rate, three properties of the registry decide which trials can be used:
# MAGIC
# MAGIC 1. **Registered after it ended.** A trial registered after its primary completion date had a known
# MAGIC    outcome at registration. Including it inflates how predictable outcomes look.
# MAGIC 2. **UNKNOWN status.** Trials whose sponsors stop updating them become UNKNOWN. That happens far more
# MAGIC    often for trials with no US site, so a stop rate computed on them undercounts stops.
# MAGIC 3. **Censoring.** Recent cohorts are still running, and the ones already finished are the fast ones.
# MAGIC    A 2022 cohort's completed-versus-stopped split is not comparable to a 2012 cohort's.
# MAGIC
# MAGIC The clean cohort used from here on: US site, registered before the end, registered 2007 to 2017.

# COMMAND ----------

traps = sql("""
    SELECT reg_year,
           AVG(CAST(reg_after_end AS INT)) AS late_registration,
           AVG(CASE WHEN site_us THEN CAST(status_group = 'unknown' AS INT) END) AS unknown_us,
           AVG(CASE WHEN NOT site_us THEN CAST(status_group = 'unknown' AS INT) END) AS unknown_non_us,
           AVG(CAST(status_group = 'ongoing' AS INT)) AS still_running
    FROM {silver_trials} WHERE reg_year BETWEEN 2000 AND 2025 GROUP BY reg_year ORDER BY reg_year
""").toPandas()
fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                    subplot_titles=("1. Registered after it ended", "2. Status UNKNOWN", "3. Still running"))
fig.add_scatter(x=traps["reg_year"], y=traps["late_registration"], line_color=PALETTE[1], showlegend=False,
                hovertemplate="%{x}: %{y:.0%}<extra></extra>", row=1, col=1)
fig.add_scatter(x=traps["reg_year"], y=traps["unknown_non_us"], name="no US site", line_color=NEUTRAL,
                hovertemplate="%{x}: %{y:.0%}<extra>no US site</extra>", row=1, col=2)
fig.add_scatter(x=traps["reg_year"], y=traps["unknown_us"], name="has a US site", line_color=POS,
                hovertemplate="%{x}: %{y:.0%}<extra>has a US site</extra>", row=1, col=2)
fig.add_scatter(x=traps["reg_year"], y=traps["still_running"], line_color=PALETTE[2], showlegend=False,
                hovertemplate="%{x}: %{y:.0%}<extra></extra>", row=1, col=3)
for c in (1, 2, 3):
    fig.add_vrect(x0=2007, x1=2017, fillcolor=PALETTE[0], opacity=0.06, line_width=0, row=1, col=c)
fig.update_yaxes(tickformat=".0%")
fig.update_layout(title="Why the analysis cohort is US trials registered 2007 to 2017")
show(fig, height=420, subtitle="Shaded: the cohort window. Share of each registration year's trials.")

# COMMAND ----------

cohort = land(sql("""
    SELECT *, CAST(overall_status = 'TERMINATED' AS INT) AS stopped
    FROM {silver_trials}
    WHERE overall_status IN ('TERMINATED', 'COMPLETED') AND site_us AND NOT reg_after_end
      AND reg_year BETWEEN 2007 AND 2017
"""), "gold_outcome_cohort", "Terminated vs completed US trials registered 2007-2017 before they ended",
    ["reg_year"])
cnt = cohort.groupBy(F.when(F.col("reg_year") <= 2014, "train").otherwise("test").alias("split")).agg(
    F.count("*").alias("n"), F.avg("stopped").alias("stop_rate")).toPandas().set_index("split")
table(cnt.reset_index())
# The trial-stopping study (analysis/trial_stopping/results/fit_prospective_us_*.json) used the same cohort,
# built from the 2026-09-29 pull. A newer snapshot will differ, so the check only runs on that pull.
if SNAP_META["source_file_mtime"][:10] == "2026-09-29":
    assert int(cnt.loc["train", "n"]) == 41206 and int(cnt.loc["test", "n"]) == 18197, "cohort differs from the study"
    print(f"cohort matches the study: {int(cnt['n'].sum()):,} trials, test stop rate "
          f"{cnt.loc['test', 'stop_rate']:.4f} (study: 0.1655)")
else:
    print("snapshot is newer than the study's 2026-09-29 pull: cohort-size check skipped")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. What gets stopped, and why
# MAGIC About one in six trials in the clean cohort was terminated. The rate ranges from under 10% to over
# MAGIC 30% across phase and sponsor combinations, and about as widely across diseases (section 7).

# COMMAND ----------

ps = sql("""
    SELECT phase_group, sponsor_class, COUNT(*) AS n, AVG(stopped) AS stop_rate
    FROM {gold_outcome_cohort} WHERE sponsor_class IN ('INDUSTRY', 'OTHER', 'NIH', 'OTHER_GOV', 'FED', 'NETWORK')
    GROUP BY 1, 2
""").toPandas()
PHASES = ["Early phase 1", "Phase 1", "Phase 1/2", "Phase 2", "Phase 2/3", "Phase 3", "Phase 4", "Not applicable"]
SPONS = ["INDUSTRY", "OTHER", "NIH", "OTHER_GOV", "FED", "NETWORK"]
zm = ps.pivot(index="sponsor_class", columns="phase_group", values="stop_rate").reindex(index=SPONS, columns=PHASES)
nm = ps.pivot(index="sponsor_class", columns="phase_group", values="n").reindex(index=SPONS, columns=PHASES)
zm = zm.where(nm >= 30)
keep = zm.notna().any(axis=1)
zm, nm, SPONS = zm[keep], nm[keep], [sp for sp, k in zip(SPONS, keep) if k]
txt = np.where(zm.notna(), zm.apply(lambda col: col.map(lambda v: f"{v:.0%}" if pd.notna(v) else "")), "")
fig = go.Figure(go.Heatmap(z=zm.to_numpy(), x=PHASES, y=[SPONSOR_LABEL[s] for s in SPONS], text=txt,
                           texttemplate="%{text}", colorscale=[[0, "#f0efec"], [0.5, "#f3a9a8"], [1, "#a8292a"]],
                           customdata=nm.to_numpy(), colorbar=dict(title="stopped", tickformat=".0%"),
                           hovertemplate="%{y}, %{x}: %{z:.1%} stopped (n=%{customdata:,})<extra></extra>"))
fig.update_layout(title="Stop rate by phase and sponsor")
show(fig, height=420, subtitle="Terminated share of terminated + completed, clean cohort. Cells with fewer than 30 trials are blank.")

# COMMAND ----------

reasons = sql("""
    SELECT stop_reason, COUNT(*) AS n FROM {silver_trials}
    WHERE overall_status = 'TERMINATED' AND stop_reason IS NOT NULL GROUP BY 1 ORDER BY n DESC
""").toPandas()
reasons["share"] = reasons["n"] / reasons["n"].sum()
by_sp = sql("""
    SELECT stop_reason, CASE WHEN sponsor_class = 'INDUSTRY' THEN 'Industry' ELSE 'Non-industry' END AS sponsor, COUNT(*) AS n
    FROM {silver_trials} WHERE overall_status = 'TERMINATED' AND stop_reason IS NOT NULL GROUP BY 1, 2
""").toPandas()
by_sp["share"] = by_sp["n"] / by_sp.groupby("sponsor")["n"].transform("sum")
order = reasons["stop_reason"].tolist()
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                    subplot_titles=("All terminated trials", "Industry vs everyone else"))
fig.add_bar(y=reasons["stop_reason"], x=reasons["share"], orientation="h", marker_color=PALETTE[0], showlegend=False,
            text=reasons["share"].map(lambda v: f"{v:.0%}"), textposition="outside", customdata=reasons["n"],
            hovertemplate="%{y}: %{x:.1%} (%{customdata:,} trials)<extra></extra>", row=1, col=1)
for sp, c in [("Industry", PALETTE[1]), ("Non-industry", PALETTE[0])]:
    s = by_sp[by_sp["sponsor"] == sp].set_index("stop_reason").reindex(order)
    fig.add_bar(y=s.index, x=s["share"], orientation="h", name=sp, marker_color=c,
                hovertemplate="%{y}: %{x:.1%}<extra>" + sp + "</extra>", row=1, col=2)
fig.update_xaxes(tickformat=".0%", range=[0, reasons["share"].max() * 1.18], row=1, col=1)
fig.update_xaxes(tickformat=".0%", row=1, col=2)
fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=order)
fig.update_layout(title="Trials are stopped mostly for logistics, rarely for safety", barmode="group")
show(fig, height=480, subtitle="'Why stopped' text classified by ordered keyword rules. Companies cite business reasons; academics cite enrollment and funding.")

# COMMAND ----------

ry = sql("""
    SELECT year(end_date) AS stop_year, stop_reason, COUNT(*) AS n FROM {silver_trials}
    WHERE overall_status = 'TERMINATED' AND stop_reason IS NOT NULL AND year(end_date) BETWEEN 2008 AND 2025
    GROUP BY 1, 2
""").toPandas()
ry["share"] = ry["n"] / ry.groupby("stop_year")["n"].transform("sum")
ry = ry.sort_values(["stop_reason", "stop_year"])
fig = px.line(ry[ry["stop_reason"].isin(["COVID-19", "Enrollment", "Business decision", "Funding", "Safety"])],
              x="stop_year", y="share", color="stop_reason", labels={"stop_year": "year the trial stopped", "share": "share of that year's stops"})
fig.update_yaxes(tickformat=".0%")
fig.update_layout(title="COVID-19 briefly became the leading reason trials stopped")
show(fig, height=420, subtitle="Share of terminated trials by the year they stopped (primary completion date).")

# COMMAND ----------

dur = sql("""
    SELECT phase_group, status_group, percentile_approx(duration_months, array(0.25, 0.5, 0.75)) AS q, COUNT(*) AS n
    FROM {gold_outcome_cohort} WHERE duration_months BETWEEN 0 AND 240 AND phase_group IN ('Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 'Not applicable')
    GROUP BY 1, 2
""").toPandas()
dur[["q25", "q50", "q75"]] = pd.DataFrame(dur["q"].tolist(), index=dur.index)
fig = go.Figure()
for i, (sg, name, c) in enumerate([("completed", "completed", POS), ("stopped", "terminated", NEG)]):
    s = dur[dur["status_group"] == sg].set_index("phase_group").reindex(["Phase 1", "Phase 2", "Phase 3", "Phase 4", "Not applicable"])
    fig.add_scatter(x=s.index, y=s["q50"], mode="markers", name=name, marker=dict(color=c, size=12),
                    error_y=dict(type="data", symmetric=False, array=s["q75"] - s["q50"], arrayminus=s["q50"] - s["q25"], color=c),
                    offsetgroup=str(i), customdata=s["n"],
                    hovertemplate="%{x}, " + name + ": median %{y:.0f} months (n=%{customdata:,})<extra></extra>")
fig.update_layout(title="Terminated trials run about as long as completed ones before stopping", scattermode="group",
                  yaxis_title="months from start to primary completion")
show(fig, height=420, subtitle="Median with interquartile range, clean cohort. Stops are not mostly early aborts.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Design: blinding, eligibility, sites
# MAGIC Later phases are more often randomized and blinded. Industry protocols have grown steadily
# MAGIC longer, a common complaint about protocol complexity, while academic ones have not.

# COMMAND ----------

des = sql("""
    SELECT phase_group, COUNT(*) AS n,
           AVG(CAST(allocation = 'RANDOMIZED' AS INT)) AS randomized,
           AVG(CAST(masking IS NOT NULL AND masking <> 'NONE' AS INT)) AS blinded,
           AVG(CAST(has_placebo_arm AS INT)) AS placebo,
           AVG(CAST(has_dmc AS INT)) AS safety_board
    FROM {silver_trials} GROUP BY 1
""").toPandas().set_index("phase_group").reindex(PHASES)
fig = go.Figure()
for col, name, c in [("randomized", "randomized", PALETTE[0]), ("blinded", "blinded", PALETTE[2]),
                     ("placebo", "placebo arm", PALETTE[3]), ("safety_board", "data monitoring committee", PALETTE[6])]:
    fig.add_bar(x=des.index, y=des[col], name=name, marker_color=c, hovertemplate="%{x}: %{y:.0%}<extra>" + name + "</extra>")
fig.update_yaxes(tickformat=".0%")
fig.update_layout(title="Design features by phase", barmode="group")
show(fig, height=420)

# COMMAND ----------

el = sql("""
    SELECT reg_year, sponsor_class = 'INDUSTRY' AS industry, percentile_approx(elig_chars, 0.5) AS elig_chars,
           percentile_approx(n_secondary_outcomes, 0.5) AS secondary, AVG(site_n) AS sites
    FROM {silver_trials} WHERE reg_year BETWEEN 2005 AND 2025 GROUP BY 1, 2 ORDER BY 1
""").toPandas()
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                    subplot_titles=("Eligibility criteria length (characters, median)", "Secondary outcomes (median)"))
for flag, name, c in [(True, "industry", PALETTE[1]), (False, "non-industry", PALETTE[0])]:
    s = el[el["industry"] == flag]
    fig.add_scatter(x=s["reg_year"], y=s["elig_chars"], name=name, line_color=c, row=1, col=1,
                    hovertemplate="%{x}: %{y:,.0f}<extra>" + name + "</extra>")
    fig.add_scatter(x=s["reg_year"], y=s["secondary"], name=name, line_color=c, showlegend=False, row=1, col=2,
                    hovertemplate="%{x}: %{y:.0f}<extra>" + name + "</extra>")
fig.update_layout(title="Industry protocols keep getting longer")
show(fig, height=420, subtitle="Industry eligibility text has nearly tripled since 2005; academic protocols have barely changed. From 2005, when registration took off.")

# COMMAND ----------

sites = sql("""
    SELECT CASE WHEN site_n IS NULL OR site_n <= 1 THEN '1' WHEN site_n <= 5 THEN '2-5'
                WHEN site_n <= 20 THEN '6-20' WHEN site_n <= 100 THEN '21-100' ELSE '100+' END AS sites,
           COUNT(*) AS n, AVG(stopped) AS stop_rate
    FROM {gold_outcome_cohort} GROUP BY 1
""").toPandas()
SITE_ORDER = ["1", "2-5", "6-20", "21-100", "100+"]
sites = sites.set_index("sites").reindex(SITE_ORDER).reset_index()
lo, hi = wilson(sites["stop_rate"] * sites["n"], sites["n"])
# Two panels on one x axis rather than two y scales on one plot: a dual axis invites reading the
# crossing of the bar tops and the line as meaningful, and its scales are arbitrary.
fig = make_subplots(rows=1, cols=2, shared_xaxes=True, horizontal_spacing=0.1,
                    subplot_titles=["Trials, by number of sites", "Share stopped, with 95% interval"])
fig.add_bar(x=sites["sites"], y=sites["n"], marker_color=SEQ[3], showlegend=False,
            text=[f"{v:,.0f}" for v in sites["n"]], textposition="outside", textfont=dict(color=INK2, size=11),
            hovertemplate="%{x} sites: %{y:,} trials<extra></extra>", row=1, col=1)
fig.add_scatter(x=sites["sites"], y=sites["stop_rate"], mode="markers", marker=dict(color=NEG, size=10),
                showlegend=False,
                error_y=dict(type="data", symmetric=False, array=hi - sites["stop_rate"],
                             arrayminus=sites["stop_rate"] - lo, color=NEG, thickness=1.5, width=0),
                hovertemplate="%{x} sites: %{y:.1%} stopped<extra></extra>", row=1, col=2)
fig.update_yaxes(title="trials", row=1, col=1, rangemode="tozero")
fig.update_yaxes(title="stop rate", tickformat=".0%", range=[0, 0.25], row=1, col=2)
fig.update_xaxes(title="number of sites listed")
fig.update_layout(title="Most trials run at one site; only the largest stop less often")
show(fig, height=420, subtitle="Clean cohort. Caveat: the site list is the latest one, so a trial that stopped before opening sites lists fewer.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Diseases and sponsors
# MAGIC Trials are tagged with MeSH disease terms, and a trial can carry several, so the bridge table
# MAGIC `silver_trial_area` holds one row per trial and area. Cancer dominates the registry and stops
# MAGIC most often; mental health, metabolic disease, HIV and obesity trials stop least.

# COMMAND ----------

areas = sql("""
    SELECT a.area, COUNT(*) AS n, AVG(c.stopped) AS stop_rate, SUM(c.stopped) AS k,
           AVG(CAST(c.sponsor_class = 'INDUSTRY' AS INT)) AS industry_share
    FROM {gold_outcome_cohort} c JOIN {silver_trial_area} a USING (nct_id)
    GROUP BY a.area HAVING COUNT(*) >= 200 ORDER BY stop_rate DESC
""").toPandas()
overall = cohort.agg(F.avg("stopped")).first()[0]
areas["lo"], areas["hi"] = wilson(areas["k"], areas["n"])
fig = go.Figure()
fig.add_scatter(x=areas["stop_rate"], y=areas["area"], mode="markers",
                marker=dict(size=np.sqrt(areas["n"]) / 2.2, color=areas["industry_share"], colorscale=SEQ_SCALE,
                            cmin=0, cmax=1, line=dict(width=0.5, color=INK2),
                            colorbar=dict(title="industry<br>share", tickformat=".0%")),
                error_x=dict(type="data", symmetric=False, array=areas["hi"] - areas["stop_rate"],
                             arrayminus=areas["stop_rate"] - areas["lo"], color=AXIS),
                customdata=np.c_[areas["n"], areas["industry_share"]],
                hovertemplate="%{y}: %{x:.1%} stopped<br>%{customdata[0]:,} trials, %{customdata[1]:.0%} industry<extra></extra>")
fig.add_vline(x=overall, line=dict(color=INK2, dash="dot"), annotation_text=f"all trials {overall:.1%}",
              annotation_position="top")
fig.update_xaxes(tickformat=".0%", title="stop rate (95% interval)")
fig.update_yaxes(autorange="reversed", automargin=True)
fig.update_layout(title="Stop rate by disease area")
show(fig, height=640, subtitle="Clean cohort, areas with 200+ trials. Dot size = trial count; colour = share industry-sponsored.")

# COMMAND ----------

top_sp = sql("""
    SELECT industry_sponsor, COUNT(*) AS n, SUM(stopped) AS k, AVG(stopped) AS stop_rate,
           AVG(CAST(phase_group IN ('Phase 1', 'Early phase 1') AS INT)) AS phase1_share
    FROM {gold_outcome_cohort} WHERE industry_sponsor IS NOT NULL
    GROUP BY 1 ORDER BY n DESC LIMIT 25
""").toPandas().sort_values("stop_rate")
top_sp["lo"], top_sp["hi"] = wilson(top_sp["k"], top_sp["n"])
ind_rate = cohort.filter("sponsor_class = 'INDUSTRY'").agg(F.avg("stopped")).first()[0]
fig = go.Figure()
fig.add_scatter(x=top_sp["stop_rate"], y=top_sp["industry_sponsor"], mode="markers",
                marker=dict(size=10, color=np.where(top_sp["lo"] > ind_rate, NEG, np.where(top_sp["hi"] < ind_rate, POS, NEUTRAL))),
                error_x=dict(type="data", symmetric=False, array=top_sp["hi"] - top_sp["stop_rate"],
                             arrayminus=top_sp["stop_rate"] - top_sp["lo"], color=AXIS),
                customdata=np.c_[top_sp["n"], top_sp["phase1_share"]],
                hovertemplate="%{y}: %{x:.1%} stopped<br>%{customdata[0]:,} trials, %{customdata[1]:.0%} phase 1<extra></extra>")
fig.add_vline(x=ind_rate, line=dict(color=INK2, dash="dot"), annotation_text=f"all industry {ind_rate:.1%}",
              annotation_position="top")
fig.update_xaxes(tickformat=".0%", title="stop rate (95% interval)")
fig.update_yaxes(automargin=True)
fig.update_layout(title="The 25 busiest industry sponsors: who stops more often")
show(fig, height=680, subtitle="Clean cohort. Red/blue = interval clears the industry average. Much of the spread is phase mix: phase 1 programs stop less.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Predicting early stopping with Spark ML
# MAGIC Can registration-time facts predict which trials will be terminated? A Spark ML pipeline
# MAGIC (`StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler` → `LogisticRegression`)
# MAGIC is trained on trials registered 2007 to 2014 and scored once on 2015 to 2017, a time split, so the
# MAGIC model never sees the future.
# MAGIC
# MAGIC Features exclude anything recorded after the trial began: no enrollment counts (overwritten with
# MAGIC the actual figure at the end), no dates, no stop reason. The metric is **average precision** (area
# MAGIC under the precision-recall curve), because only one trial in six is stopped. For reference, the
# MAGIC study's gradient-boosted model scored 0.302 on the same test set, and phase plus sponsor alone 0.217.
# MAGIC
# MAGIC The run is logged to MLflow with its parameters, metrics and a lift chart.

# COMMAND ----------

CAT = ["phase_group", "sponsor_class", "allocation", "intervention_model", "primary_purpose", "masking", "sex"]
BOOL = (["collab_industry", "has_dmc", "fda_drug", "fda_device", "has_placebo_arm", "healthy_volunteers"]
        + [c for c in silver.columns if c.startswith("itype_")] + MESH)
NUM = ["n_collaborators", "n_arms", "n_interventions", "n_primary_outcomes", "n_secondary_outcomes", "n_conditions",
       "site_n_countries", "min_age_years", "max_age_years", "reg_lag_days"]
LOG = ["elig_chars", "site_n"]
model_df = cohort.select(
    "nct_id", "reg_year", F.col("stopped").cast("double").alias("label"),
    *[F.coalesce(F.col(c), F.lit("missing")).alias(c) for c in CAT],
    *[F.coalesce(F.col(c).cast("double"), F.lit(0.0)).alias(c) for c in BOOL],
    *[F.coalesce(F.col(c).cast("double"), F.lit(-1.0)).alias(c) for c in NUM],
    *[F.log1p(F.coalesce(F.col(c).cast("double"), F.lit(0.0))).alias(f"log_{c}") for c in LOG],
)
FEATS_NUM = BOOL + NUM + [f"log_{c}" for c in LOG]
train_df, test_df = model_df.filter("reg_year <= 2014"), model_df.filter("reg_year BETWEEN 2015 AND 2017")


def average_precision(y, s):
    order = np.argsort(-s, kind="mergesort")
    y = np.asarray(y)[order]
    tp = np.cumsum(y)
    return float(np.sum((tp / np.arange(1, len(y) + 1))[y == 1]) / max(y.sum(), 1))


def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def readable(name: str) -> str:
    """'phase_group_oh_Phase 2' or 'phase_group_Phase 2' -> 'phase_group = Phase 2'; numeric names unchanged."""
    for c in CAT:
        for sep in (f"{c}_oh_", f"{c}_"):
            if name.startswith(sep):
                return f"{c} = {name[len(sep):]}"
    return name


def fit_spark_ml():
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    from pyspark.ml.functions import vector_to_array
    stages = [StringIndexer(inputCols=CAT, outputCols=[f"{c}_ix" for c in CAT], handleInvalid="keep"),
              OneHotEncoder(inputCols=[f"{c}_ix" for c in CAT], outputCols=[f"{c}_oh" for c in CAT], handleInvalid="keep"),
              VectorAssembler(inputCols=[f"{c}_oh" for c in CAT] + FEATS_NUM, outputCol="raw"),
              StandardScaler(inputCol="raw", outputCol="features", withMean=False),
              LogisticRegression(featuresCol="features", labelCol="label", regParam=0.01, elasticNetParam=0.0, maxIter=100)]
    pm = Pipeline(stages=stages).fit(train_df)
    scored = pm.transform(test_df)
    pred = scored.select("label", vector_to_array("probability")[1].alias("p")).toPandas()
    return pm, scored.schema["raw"].metadata, pred


scores, engine, coefs = None, None, None
if TRAIN_MODEL:
    t0 = time.time()
    try:
        pm, raw_meta, pred = fit_spark_ml()
    except Exception as e:  # noqa: BLE001  (serverless environments before v4 lack pyspark.ml under Spark Connect)
        pm = None
        print(f"Spark ML unavailable here ({type(e).__name__}: {str(e)[:160]}); falling back to scikit-learn")
    if pm is not None:
        scores = (pred["label"].to_numpy().astype(int), pred["p"].to_numpy())
        engine = "Spark ML LogisticRegression"
        # Slot names come from the assembled vector's ML attributes, so they always line up with the weights.
        w = pm.stages[-1].coefficients.toArray()
        attrs = (raw_meta or {}).get("ml_attr", {}).get("attrs")
        if attrs:
            slots = sorted((a for grp in attrs.values() for a in grp), key=lambda a: a["idx"])
            assert len(slots) == len(w), f"{len(slots)} feature names for {len(w)} coefficients"
            names = [readable(a["name"]) for a in slots]
        else:
            print("vector metadata not returned by this Spark client: coefficients shown by position")
            names = [f"feature {i}" for i in range(len(w))]
        coefs = pd.DataFrame({"feature": names, "coef": w})
    else:
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression as SkLR
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder as SkOHE, StandardScaler as SkSS
        tr, te = train_df.toPandas(), test_df.toPandas()
        ct = ColumnTransformer([("cat", SkOHE(handle_unknown="ignore"), CAT), ("num", SkSS(), FEATS_NUM)])
        sk = make_pipeline(ct, SkLR(C=1.0, max_iter=2000)).fit(tr[CAT + FEATS_NUM], tr["label"])
        scores = (te["label"].to_numpy().astype(int), sk.predict_proba(te[CAT + FEATS_NUM])[:, 1])
        engine = "scikit-learn LogisticRegression (fallback)"
        names = [n.split("__", 1)[1] for n in sk[0].get_feature_names_out()]
        coefs = pd.DataFrame({"feature": [readable(n) for n in names], "coef": sk[-1].coef_[0]})
    y, s = scores
    ap, roc = average_precision(y, s), auc(y, s)
    base = y.mean()
    print(f"{engine}: trained in {time.time() - t0:.0f}s | test AP {ap:.3f} (base rate {base:.3f}, study GBM 0.302) | AUC {roc:.3f}")
else:
    print("train_model = no: section 8 skipped")

# COMMAND ----------

if scores is not None:
    y, s = scores
    dec = pd.DataFrame({"y": y, "s": s})
    dec["decile"] = pd.qcut(dec["s"].rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    lift = dec.groupby("decile").agg(n=("y", "size"), k=("y", "sum"), rate=("y", "mean")).reset_index()
    lift["lo"], lift["hi"] = wilson(lift["k"], lift["n"])
    top = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index).head(16).sort_values("coef")
    top["feature"] = top["feature"].str.replace("mesh_", "disease: ").str.replace("itype_", "intervention: ")

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.28,
                        subplot_titles=("Stop rate by predicted-risk decile (test set)", "Strongest coefficients (standardized)"))
    fig.add_bar(x=lift["decile"], y=lift["rate"], marker_color=np.where(lift["rate"] > base, NEG, POS), showlegend=False,
                error_y=dict(type="data", symmetric=False, array=lift["hi"] - lift["rate"], arrayminus=lift["rate"] - lift["lo"], color=INK2),
                hovertemplate="decile %{x}: %{y:.1%} stopped<extra></extra>", row=1, col=1)
    fig.add_hline(y=base, line=dict(color=INK2, dash="dot"), row=1, col=1)
    fig.add_bar(y=top["feature"], x=top["coef"], orientation="h", showlegend=False,
                marker_color=np.where(top["coef"] > 0, NEG, POS), hovertemplate="%{y}: %{x:+.3f}<extra></extra>", row=1, col=2)
    fig.update_xaxes(title="decile (1 = highest predicted risk)", dtick=1, row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(automargin=True, row=1, col=2)
    fig.update_layout(title=f"The model ranks risk: top decile stopped {lift['rate'].iloc[0]:.0%} vs {base:.0%} overall")
    show(fig, height=520, subtitle=f"{engine}. AP {ap:.3f}, AUC {roc:.3f}. Red raises predicted risk, blue lowers it.")
    LIFT_FIG = fig

# COMMAND ----------

if scores is not None:
    try:
        import mlflow
        if ON_DATABRICKS:
            mlflow.set_tracking_uri("databricks")
            user = spark.sql("SELECT current_user()").first()[0]
            mlflow.set_experiment(f"/Users/{user}/ctgov_trial_stopping")
        else:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # local runs only; Databricks tracks the run
            mlflow.set_tracking_uri("file:" + os.path.abspath("mlruns_local"))
            mlflow.set_experiment("ctgov_trial_stopping")
        with mlflow.start_run(run_name="logreg_registration_features") as run:
            mlflow.log_params({"engine": engine, "train_years": "2007-2014", "test_years": "2015-2017",
                               "cohort": "US site, registered before end, terminated vs completed",
                               "n_categorical": len(CAT), "n_numeric": len(FEATS_NUM), "reg_param": 0.01})
            mlflow.log_metrics({"test_average_precision": ap, "test_auc": roc, "test_base_rate": float(base),
                                "top_decile_stop_rate": float(lift["rate"].iloc[0]),
                                "n_train": float(train_df.count()), "n_test": float(len(y))})
            mlflow.log_figure(LIFT_FIG, "lift_and_coefficients.html")
            mlflow.log_text(coefs.sort_values("coef").to_csv(index=False), "coefficients.csv")
        print(f"MLflow run logged: {run.info.run_id}")
    except ImportError:
        print("mlflow not installed here: run not logged")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Delta engineering: a registry refresh
# MAGIC ClinicalTrials.gov changes daily: statuses move, new trials appear. A refresh should update the
# MAGIC table in place, keep an audit trail of what changed, and be reversible. Shown on a copy so the
# MAGIC analysis tables stay untouched (skipped when Delta writes are off):
# MAGIC 1. Enable the **change data feed** on a copy of `silver_trials`.
# MAGIC 2. **MERGE** a simulated refresh: 500 recruiting trials become terminated, 200 new trials arrive.
# MAGIC 3. Read exactly those changes back with `table_changes()`.
# MAGIC 4. **RESTORE** the table to its pre-refresh version.

# COMMAND ----------

if WRITE_DELTA:
    tgt = N("silver_trials_cdf_demo")
    spark.sql(f"CREATE OR REPLACE TABLE {tgt} TBLPROPERTIES (delta.enableChangeDataFeed = true) "
              f"AS SELECT nct_id, overall_status, status_group, why_stopped, reg_year FROM {N('silver_trials')}")
    v_before = spark.sql(f"DESCRIBE HISTORY {tgt}").agg(F.max("version")).first()[0]
    spark.sql(f"""
        MERGE INTO {tgt} t
        USING (
            SELECT nct_id, 'TERMINATED' AS overall_status, 'stopped' AS status_group,
                   'Simulated refresh: sponsor decision' AS why_stopped, reg_year
            FROM (SELECT * FROM {tgt} WHERE overall_status = 'RECRUITING' ORDER BY nct_id LIMIT 500)
            UNION ALL
            SELECT printf('NCT9%07d', id) AS nct_id, 'NOT_YET_RECRUITING', 'ongoing', NULL, 2026 FROM range(200)
        ) s ON t.nct_id = s.nct_id
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    m = spark.sql(f"DESCRIBE HISTORY {tgt}").orderBy(F.desc("version")).first()["operationMetrics"]
    print(f"MERGE: {m.get('numTargetRowsUpdated')} updated, {m.get('numTargetRowsInserted')} inserted")
    changes = spark.sql(f"SELECT _change_type, COUNT(*) AS n FROM table_changes('{tgt}', {v_before + 1}) GROUP BY 1 ORDER BY 1")
    table(changes)
    spark.sql(f"RESTORE TABLE {tgt} TO VERSION AS OF {v_before}")
    print(f"restored to version {v_before}: {spark.table(tgt).count():,} rows "
          f"(silver_trials has {spark.table(N('silver_trials')).count():,})")
    table(spark.sql(f"DESCRIBE HISTORY {tgt}").select("version", "timestamp", "operation"))
else:
    print("Delta writes are off (write_delta = no, or not on Databricks): change feed, MERGE and RESTORE skipped")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Takeaways
# MAGIC - **Registration is driven by rules.** The 2005 journal policy and the 2007 US law produced the two
# MAGIC   jumps in registrations; academic sponsors now outnumber industry.
# MAGIC - **Outcome data needs a careful cohort.** Late registration, UNKNOWN status (much more common
# MAGIC   outside the US) and censoring of recent years would each bias a naive stop rate. The cohort here
# MAGIC   reproduces the trial-stopping study's exactly (41,206 train and 18,197 test trials).
# MAGIC - **Trials stop for logistics more than medicine.** Slow enrollment, money and business decisions
# MAGIC   outweigh safety and efficacy, and COVID-19 briefly led in 2020.
# MAGIC - **Stopping is partly predictable from registration.** A logistic model on registration-time
# MAGIC   features roughly doubles the stop rate in its top-risk decile. The study's gradient-boosted model
# MAGIC   (AP 0.302) does somewhat better.
# MAGIC
# MAGIC Data: ClinicalTrials.gov (U.S. National Library of Medicine). Code:
# MAGIC [github.com/Zanderl1987/ClinicalTrialsGovParser](https://github.com/Zanderl1987/ClinicalTrialsGovParser).
