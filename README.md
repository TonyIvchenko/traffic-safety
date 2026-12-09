# Traffic Safety

US-wide traffic incident risk modeling and map overlay design.

This app is self-contained. You can run it directly with:

```bash
python src/main.py
```

## Current Build

The current standalone app includes:

- an offline nationwide baseline trained from `FARS` fatal-crash data
- hourly NOAA `ISD-Lite` weather joins for training
- a weekly overlay generated from model output plus station climatology fallback
- a manual predictor tab that uses climatology when live weather is not requested
- a live predictor tab and `/api/live-risk` endpoint that can use:
  - `NWS` first, with no API key
  - `OpenWeather` if `TRAFFIC_SAFETY_ENABLE_OPENWEATHER=1` and `OPENWEATHER_API_KEY` is set
  - `Tomorrow.io` if `TRAFFIC_SAFETY_ENABLE_TOMORROW_IO=1` and `TOMORROW_IO_API_KEY` is set

If you want the interactive map basemap, set `GMAPS_API_KEY` first:

```bash
export GMAPS_API_KEY=your_google_maps_key
python src/main.py
```

The goal here is not a one-state demo. The goal is a nationwide system that can:

- train offline on historical incident, weather, and road-context data
- score risk online for the next hour or next few hours
- render a map overlay that changes by time of day, day of week, weather, and live conditions

## Offline Pipeline

To rebuild the full offline stack inside the shared `playground` conda env:

```bash
conda run -n playground python scripts/build_dataset.py
conda run -n playground python scripts/download_weather.py
conda run -n playground python scripts/train_model.py
conda run -n playground python scripts/generate_tiles.py
```

That pipeline writes:

- processed incidents under `data/processed`
- processed NOAA weather under `data/processed/weather`
- the trained bundle at `models/traffic_safety.joblib`
- the overlay tiles at `tiles`

## Geographic Enrichment & Costs

Grant, equity, and countermeasure analysis need each road segment and H3 cell
tagged with its county and census tract, plus a way to value crashes in dollars.

```bash
conda run -n playground python scripts/download_geographies.py   # TIGER county + tract shapefiles
conda run -n playground python scripts/build_geo_lookup.py       # centroid -> county/tract GEOID
```

That writes county/tract lookups to `data/processed/geo/`:

- `segment_geoid.csv.gz` — `segment_id, county_geoid, tract_geoid`
- `cell_geoid.csv.gz` — `cell_id, county_geoid, tract_geoid`

Supporting modules:

- `src/geo_lookup.py` — `county_of(lat, lon)` / `tract_of(lat, lon)` via a shapely
  point-in-polygon index over the TIGER boundaries (requires `shapely`).
- `src/crash_costs.py` — FHWA KABCO comprehensive crash costs (2016 USD,
  `FHWA-SA-17-071`) plus `expected_annual_cost(...)` and `benefit_cost(...)` for
  HSIP/SS4A benefit-cost analysis.

## Live Provider Flags

Feature flags are environment-variable based:

```bash
export TRAFFIC_SAFETY_ENABLE_NWS=1
export TRAFFIC_SAFETY_ENABLE_OPENWEATHER=0
export TRAFFIC_SAFETY_ENABLE_TOMORROW_IO=0
export TRAFFIC_SAFETY_LIVE_PROVIDERS=nws,openweather,tomorrow
```

Optional paid providers:

```bash
export TRAFFIC_SAFETY_ENABLE_OPENWEATHER=1
export OPENWEATHER_API_KEY=...

export TRAFFIC_SAFETY_ENABLE_TOMORROW_IO=1
export TOMORROW_IO_API_KEY=...
```

## Public API (`/v1`)

A versioned, openly accessible REST API exposes the model outputs for external
consumers. Interactive docs are served at `/v1/docs` (Swagger) and `/v1/redoc`;
the schema is at `/v1/openapi.json`. By default there is **no authentication** —
access is controlled only by a per-client-IP rate limiter. Deployments that need
tiered limits can turn on [optional API keys](#api-keys--tiering).

### APIs at a glance

| Area | Prefix | What it does |
|---|---|---|
| Core risk | `/v1/risk/*` | Point, weekly curve, route, and bbox-area crash risk (climatology or live) |
| VRU risk | `/v1/vru/*` | Pedestrian/cyclist crash-risk layer (point + weekly), from FARS VRU-only history |
| Traffic exposure | `/v1/exposure/*` | AADT (FHWA HPMS) for crashes-per-VMT normalization |
| Work zones | `/v1/work-zones/*` | Active WZDx construction zones near a point + screening risk multiplier |
| Traffic speed | `/v1/speed/*` | NPMRDS congestion + U-shaped speed-risk index (congestion and speeding) |
| [Safety grants](#federal-safety-grant-analysis-ss4a--hsip) | `/v1/grants/*` | SS4A/HSIP analysis: HIN, systemic risk, benefit-cost per jurisdiction |
| [Equity](#equity--justice40-overlay) | `/v1/equity/*` | SVI + Justice40 overlay, hotspots, disparity, choropleth |
| [Countermeasures](#countermeasure-recommendations-fhwa-cmfs) | `/v1/countermeasures/*` | FHWA CMF treatments + benefit-cost for HIN segments |
| [Outcome evaluation](#countermeasure-outcome-evaluation-empirical-bayes) | `/v1/evaluation/*` | Empirical-Bayes before/after CMF (regression-to-the-mean corrected) |
| [Program builder](#safety-program-builder-equity-weighted-benefit-cost) | `/v1/program/*` | Bundle candidate projects into a budget-constrained SS4A/HSIP program |
| [Trend analytics](#crash-trend--emerging-hotspot-analytics) | `/v1/trends/*` | Mann-Kendall trend + emerging-hotspot classification: where crashes are rising |
| [Impact dashboard](#impact-dashboard) | `/v1/impact/*` | One rollup: crashes averted, investment targeted, equity gaps |
| [Road Risk Advisory](#road-risk-advisory-aqi-for-driving) | `/v1/advisory/*` | Relative "AQI for driving" — point, region, national |
| [Proactive alerts](#proactive-alerts-watches) | `/v1/watches/*` | Subscribe to alerts when risk is unusual for a place/time (point/route/area/region) |
| [Emergency](#emergency-response--evacuation) | `/v1/emergency/*` | Nearest facilities, evacuation routing, regional readiness |
| [Open data](#open-data--validation) | `/v1/datasets/*`, `/v1/validation/*` | Dataset catalog + download, data-quality validation |
| [Unified profile](#unified-location-profile) | `/v1/profile/*` | One call joining risk + equity + countermeasure + facility for a point or route |
| [API keys](#api-keys--tiering) | `/v1/keys/*` | Optional tiered keys (rate + daily quota) with per-instance usage metering |
| Discovery | `/v1/meta`, `/v1/health`, `/v1/model/report`, `/v1/model/card` | Capabilities, liveness, calibration backtest, model card |

Core risk endpoints:

| Method & path | Purpose |
|---|---|
| `GET /v1/health` | API liveness + model readiness |
| `GET /v1/meta` | Discovery: coverage bbox, frames, risk bands, providers, limits, units |
| `GET /v1/risk/point` | Risk at one point — `mode=climatology` (default) or `mode=live` |
| `GET /v1/risk/point/weekly` | Full 168-hour risk curve for a point + safest/riskiest hour |
| `POST /v1/risk/route` | Score a drive (waypoints or GeoJSON LineString) — per-step risk, route index, riskiest stretch |
| `GET /v1/risk/area` | Scored road segments in a bounding box |

The geospatial endpoints (`/v1/risk/route`, `/v1/risk/area`) accept
`?format=geojson` and return a GeoJSON `FeatureCollection` (`application/geo+json`)
that drops straight into Leaflet/Mapbox/QGIS. Risk responses use SI units
(`celsius`, `m/s`, `km`) and a `risk_score` probability in `[0, 1]`.

`GET /v1/risk/point?context=true` adds a transparent **screening overlay** that
multiplies the base model score by current dynamic hazards — active WZDx work
zones and NPMRDS congestion/speeding at that location — returning each factor and
an `adjusted_risk_score`. The base model score is never mutated; the overlay is a
screening aid, not a recalibrated model, and hazard-layer coverage is uneven.
`POST /v1/risk/route?context=true` applies the same overlay to every sampled
point and adds a route-level `context` block with the adjusted-score aggregates
(mean, max, level, high-risk fraction) alongside the untouched base aggregates.
`POST /v1/risk/route/compare?context=true` goes one step further and ranks the
candidate routes by their hazard-adjusted risk (`ranking_basis: adjusted_context`),
so the recommendation reflects which route is safest given current conditions.
`GET /v1/advisory/point?context=true` adds the same overlay and a hazard-adjusted
advisory — the "AQI for driving" level/percentile recomputed from the adjusted
score against this location's normal week — in a `context` block, leaving the
base advisory untouched.
`GET /v1/advisory/region?mode=live&context=true` applies the overlay to every
sampled grid point in the metro, re-aggregates (p90), and returns a `context`
block with the hazard-adjusted regional advisory plus how many sampled points
carry hazards — so you can see *where* in the metro conditions bite, not just a
uniform scaling. (Hazards are current conditions, so the overlay needs
`mode=live`; in climatology mode the block reports `applied: false`.)

Examples:

```bash
# Climatological point risk (Fri 5pm, September, downtown LA)
curl "http://127.0.0.1:8080/v1/risk/point?lat=34.0522&lon=-118.2437&day_of_week=5&hour=17&month=9"

# Live point risk (current NWS conditions)
curl "http://127.0.0.1:8080/v1/risk/point?lat=34.0522&lon=-118.2437&mode=live"

# When is this spot safest during the week?
curl "http://127.0.0.1:8080/v1/risk/point/weekly?lat=34.0522&lon=-118.2437&month=9"

# Score a drive (climatological), as GeoJSON
curl -X POST "http://127.0.0.1:8080/v1/risk/route?format=geojson" \
  -H 'Content-Type: application/json' \
  -d '{"waypoints": [[-118.2437,34.0522],[-118.40,34.02],[-118.49,34.02]],
       "mode":"climatology","day_of_week":5,"hour":17,"month":9,"sample_spacing_km":3.0}'

# Scored segments in a bounding box
curl "http://127.0.0.1:8080/v1/risk/area?min_lat=33.9&max_lat=34.2&min_lon=-118.5&max_lon=-118.1"
```

Configuration (all optional):

```bash
# Rate limiting (in-process, per client IP; limits are per server instance)
export TRAFFIC_SAFETY_RATE_LIMIT_PER_MIN=120   # default 120; set 0 or ENABLED=0 to disable
export TRAFFIC_SAFETY_RATE_LIMIT_BURST=120     # default = per-minute rate
export TRAFFIC_SAFETY_RATE_LIMIT_ENABLED=1

# Optional API keys / tiering (off by default; see "API keys & tiering")
export TRAFFIC_SAFETY_API_KEYS_ENABLED=1       # turn the keyed middleware on
export TRAFFIC_SAFETY_API_ADMIN_TOKEN=change-me  # required to mint/manage keys
export TRAFFIC_SAFETY_API_REQUIRE_KEY=0        # 1 = reject anonymous /v1 traffic
export TRAFFIC_SAFETY_API_KEY_DB=/data/api_keys.sqlite3

# CORS for browser clients (comma-separated origins; default "*")
export TRAFFIC_SAFETY_CORS_ORIGINS="*"

# Public origin of this deployment. When set, the citizen-facing pages emit a
# canonical link and og:url so shared links preview and canonicalize correctly;
# left unset, neither is emitted (a canonical URL must be absolute and trusted).
export SITE_PUBLIC_URL=https://roadriskmonitor.example

# Precompute per-region weekly profiles at startup so the first national advisory
# / readiness request skips the ~3 s cold-start (off by default)
export TRAFFIC_SAFETY_WARM_ON_START=1

# Artifact locations (default to models/ and tiles/ in the repo) — point these at
# mounted volumes in a container deployment
export TRAFFIC_SAFETY_MODEL_PATH=/data/models/traffic_safety.joblib
export TRAFFIC_SAFETY_SEGMENT_MODEL_PATH=/data/models/traffic_safety_segments.joblib
export TRAFFIC_SAFETY_TILES_DIR=/data/tiles
```

Successful `/v1` responses carry `X-RateLimit-Limit` / `X-RateLimit-Remaining`;
throttled requests return `429` with `Retry-After`.

## API keys & tiering

API keys are **off by default** — the service stays openly accessible with the
anonymous IP rate limiter above. Set `TRAFFIC_SAFETY_API_KEYS_ENABLED=1` to turn
on a keyed middleware that attributes each `/v1` request to an identity and
applies that identity's **tier**:

| Tier | Per-minute | Daily quota | Issuable |
|---|---|---|---|
| `anonymous` | 120 (or your IP-limiter rate) | 10,000 | — |
| `free` | 240 | 50,000 | ✅ |
| `standard` | 1,200 | 1,000,000 | ✅ |
| `enterprise` | 6,000 | unlimited | ✅ |

A request presents its key as `X-API-Key: <key>` (or `Authorization: Bearer
<key>`); anything without a valid key falls back to the `anonymous` tier, keyed
by client IP. Set `TRAFFIC_SAFETY_API_REQUIRE_KEY=1` to reject anonymous traffic
instead. Responses add `X-API-Key-Tier` and, for keyed tiers, the
`X-RateLimit-Quota` / `X-RateLimit-Quota-Remaining` headers.

Keys are **minted by an operator**, gated by `TRAFFIC_SAFETY_API_ADMIN_TOKEN`
(sent as the `X-Admin-Token` header). The raw key is returned **once** at
creation — only its SHA-256 hash is stored, so a leaked database never exposes a
usable key.

```bash
# Mint a key (admin); the response's api_key is shown only this once
curl -X POST "http://127.0.0.1:8080/v1/keys" \
  -H "X-Admin-Token: $TRAFFIC_SAFETY_API_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"tier": "standard", "label": "Acme Traffic Dept"}'

# Check your tier, limits, and usage with the key itself
curl "http://127.0.0.1:8080/v1/keys/me" -H "X-API-Key: rsk_..."

# Operator views (admin): list keys with usage, revoke, delete
curl "http://127.0.0.1:8080/v1/keys" -H "X-Admin-Token: $TRAFFIC_SAFETY_API_ADMIN_TOKEN"
curl -X POST "http://127.0.0.1:8080/v1/keys/<id>/revoke" -H "X-Admin-Token: $TRAFFIC_SAFETY_API_ADMIN_TOKEN"
```

Key *lifecycle* (create / revoke / delete) is persisted in SQLite; per-request
*usage* is counted **in memory per server instance** (like the rate limiter), so
the hot path does no disk I/O — aggregate the exported counts across replicas if
you scale horizontally. `GET /v1/meta` advertises whether keys are enabled and
the full tier table. A developer-facing portal renders at **`/developers`**: the
tier table, how to authenticate, and a "check your key" tool over
`/v1/keys/me` (no key-minting UI — issuance stays operator-only).

## Federal Safety-Grant Analysis (SS4A / HSIP)

Federal safety programs — USDOT's **Safe Streets and Roads for All (SS4A)** and
the FHWA **Highway Safety Improvement Program (HSIP)** — require a data-driven
safety analysis: a High Injury Network (HIN), systemic risk screening, a crash
summary, and benefit-cost justification. This service generates that analysis for
any jurisdiction (state, county, or census tract) directly from FARS fatal
crashes and the TIGER road network.

### Build the datasets (offline)

Requires the [geographic enrichment](#geographic-enrichment--costs) above (TIGER
county boundaries).

```bash
conda run -n playground python scripts/build_hin.py            # HIN            -> data/processed/safety/high_injury_network.parquet
conda run -n playground python scripts/build_grant_dataset.py  # per-county     -> data/reports/grant/<GEOID>.json
conda run -n playground python scripts/build_grant_index.py    # rollup index   -> data/reports/grant/index.parquet
```

- `build_hin.py` ranks segments by severity-weighted fatal crashes per km and
  flags the smallest set carrying the target share (`--target-share`, default
  50%) of the weighted total.
- `build_grant_dataset.py` aggregates the HIN, systemic risk, crash summary, and
  benefit-cost per county (`--counties 06037` to scope, `--crash-reduction` /
  `--treatment-cost-per-km` to tune the benefit-cost).
- `build_grant_index.py` flattens every county report into one Parquet table for
  fast all-jurisdiction serving.

The serving directory is configurable via `TRAFFIC_SAFETY_GRANT_DIR` (default
`data/reports/grant`), so a refreshed dataset can be dropped in without a restart.

### Serve the analysis (`/v1/grants`)

| Method & path | Purpose |
|---|---|
| `GET /v1/grants/summary?geoid=` | Headline crash + HIN + benefit-cost summary for a jurisdiction |
| `GET /v1/grants/hin?geoid=` (or `?min_lat=&max_lat=&min_lon=&max_lon=`) | HIN corridors — JSON or `?format=geojson` |
| `GET /v1/grants/report?geoid=&format=json\|html` | Full analysis — JSON, or a self-contained printable HTML deliverable |

```bash
# County headline summary
curl "http://127.0.0.1:8080/v1/grants/summary?geoid=06037"

# High Injury Network corridors as GeoJSON (drops into QGIS/Leaflet)
curl "http://127.0.0.1:8080/v1/grants/hin?geoid=06037&format=geojson"

# Download the full grant report as a standalone HTML document
curl "http://127.0.0.1:8080/v1/grants/report?geoid=06037&format=html" -o safety-analysis-06037.html
```

GEOIDs are 2-digit (state), 5-digit (county), or 11-digit (census tract);
`/v1/meta` reports how many jurisdictions are loaded.

### Methodology & disclaimers

- **Severity basis:** FARS fatal crashes only (KABCO "K"). The US-Accidents
  `Severity` field is traffic impact, not injury severity, and is deliberately
  not used for the HIN.
- **Crash costs:** FHWA comprehensive KABCO costs (2016 USD, `FHWA-SA-17-071`).
- **Systemic risk** is reported two ways: `systemic_score` (crashes per km) and,
  when the dataset is built with AADT/VMT, `systemic_score_exposure` /
  `systemic_rate_mvmt` (crashes per **million VMT**). The exposure-normalized view
  separates "how dangerous per unit of travel" from "how much traffic", so a busy
  road is not flagged merely for carrying more vehicles. AADT comes from FHWA HPMS
  (`GET /v1/exposure/point`; build the index with `scripts/build_aadt_index.py`).
- **Benefit-cost** currently applies a **placeholder** crash-reduction factor and
  a nominal per-km treatment cost; corridor-specific Crash Modification Factors
  (from the countermeasures work) are intended to replace the placeholder.
- This is **decision-support screening, not an official government determination
  or a substitute for an engineering study.** Validate corridor rankings on the
  ground before programming funds.

## Equity & Justice40 Overlay

Surfaces road segments that are both **high-risk and underserved** by joining the
risk model to two federal equity datasets at census-tract level: the CDC/ATSDR
**Social Vulnerability Index (SVI)** and the **Justice40 / CEJST** "disadvantaged
community" designation. This supports Justice40 reporting (the goal that 40% of
benefits flow to disadvantaged communities) and equitable project prioritization.

### Build the datasets (offline)

```bash
conda run -n playground python scripts/download_equity_data.py   # CDC SVI + CEJST CSVs -> data/raw/equity/
conda run -n playground python scripts/build_equity_index.py     # per-tract index      -> data/processed/equity/tract_equity.csv.gz
conda run -n playground python scripts/build_equity_overlay.py   # per-segment overlay  -> data/processed/equity/segment_equity.parquet
```

- `download_equity_data.py` fetches the source CSVs (`--svi-url` / `--cejst-url`
  override the defaults, since these federal endpoints move).
- `build_equity_index.py` joins SVI (`RPL_THEMES` percentile) and CEJST
  (`Identified as disadvantaged`) per tract.
- `build_equity_overlay.py` attaches each segment's tract equity, forecast risk,
  and crash count.

Serving paths are configurable via `TRAFFIC_SAFETY_EQUITY_PATH` (tract index) and
`TRAFFIC_SAFETY_EQUITY_OVERLAY_PATH` (segment overlay).

### Serve the analysis (`/v1/equity`)

| Method & path | Purpose |
|---|---|
| `GET /v1/equity/point?lat=&lon=` | Tract SVI percentile + band + Justice40 flag at a location |
| `GET /v1/equity/hotspots` | High-risk segments in disadvantaged / high-SVI tracts (`only_disadvantaged`, `min_svi`, bbox; JSON or `?format=geojson`) |
| `GET /v1/equity/summary?geoid=` | Crash/risk disparity for a jurisdiction (disparity ratios, SVI-weighted crash burden) |
| `GET /v1/equity/choropleth` | Tract-level equity map as GeoJSON (SVI / Justice40 / risk) |

```bash
# Equity at a point
curl "http://127.0.0.1:8080/v1/equity/point?lat=34.0522&lon=-118.2437"

# Equity-prioritized hotspots (dangerous AND underserved) as GeoJSON
curl "http://127.0.0.1:8080/v1/equity/hotspots?only_disadvantaged=true&format=geojson"

# County disparity: are crashes/risk disproportionately in disadvantaged tracts?
curl "http://127.0.0.1:8080/v1/equity/summary?geoid=06037"
```

### Provenance & caveats

- **Sources:** CDC/ATSDR SVI and CEJST (Justice40). SVI and CEJST are paired on a
  common **2010 census-tract** vintage; road segments are tagged from TIGER 2024
  (**2020 tracts**), so the overlay join covers tracts unchanged between 2010 and
  2020 and leaves re-tracted segments with unknown equity (a 2010→2020 crosswalk
  would close the gap).
- The crash-burden metric weights crashes by SVI; it is **not** a true per-capita
  rate (the index does not carry tract population).
- Equity flags describe **communities, not individuals**, and are decision-support
  inputs — not a substitute for community engagement.

## Countermeasure Recommendations (FHWA CMFs)

For each high-risk corridor, recommends proven safety countermeasures with a
benefit-cost estimate. It infers the corridor's likely crash types from its
roadway attributes, matches applicable FHWA Proven Safety Countermeasures, and
values the crashes each would avoid (via its Crash Modification Factor) against
the treatment cost.

The curated CMF table is committed at
[data/reference/countermeasures.json](data/reference/countermeasures.json)
(schema in `countermeasures.md`).

### Build the report (offline)

```bash
conda run -n playground python scripts/build_countermeasure_report.py --top-n 100 --analysis-years 5
```

Writes `data/reports/countermeasures.csv` and `.geojson` — one row per HIN
segment with its best-benefit-cost treatment. The serving store reads the HIN
parquet, configurable via `TRAFFIC_SAFETY_CM_SEGMENTS_PATH`.

### Serve the analysis (`/v1/countermeasures`)

| Method & path | Purpose |
|---|---|
| `GET /v1/countermeasures/segment?segment_id=` | Ranked treatments for a segment, each with CMF + benefit-cost |
| `GET /v1/countermeasures/hotspots` | Top crash-risk segments each with a recommended treatment (bbox, `min_fatal_crashes`; JSON or `?format=geojson`) |

```bash
# Ranked treatments for one HIN segment
curl "http://127.0.0.1:8080/v1/countermeasures/segment?segment_id=<id>"

# Hotspots in a bbox, each with a recommended treatment, as GeoJSON
curl "http://127.0.0.1:8080/v1/countermeasures/hotspots?min_lat=33.9&max_lat=34.2&min_lon=-118.5&max_lon=-118.1&format=geojson"
```

The corridor-specific CMFs also drive the grant benefit-cost by default
(`scripts/build_grant_dataset.py --benefit-cost-method cmf`, with `flat` as a
fallback).

### Methodology & disclaimers

- **CMFs:** a CMF multiplies expected crashes (CMF < 1 reduces them); the crash
  reduction factor is `CRF = 1 − CMF`. Stacked treatments combine with a
  conservative diminishing-returns rule, not naive multiplication.
- **Benefit-cost** values avoided crashes at the FHWA comprehensive fatal-crash
  cost, discounted over the treatment service life.
- Each recommendation carries a `cmf_confidence` (from the CMF Clearinghouse star
  rating). Roadway context is inferred from MTFCC (urban assumed when unknown).
- These are **representative screening values**, not project-specific CMFs, and
  **not a substitute for an engineering study** before programming funds.

## Countermeasure Outcome Evaluation (Empirical Bayes)

Did a treatment actually work? A naive before/after crash comparison is biased by
**regression to the mean** — sites get treated after a bad spell and would have
improved anyway. The Empirical-Bayes (EB) method (AASHTO Highway Safety Manual,
Hauer) corrects for this by blending each site's observed before-period crashes
with a Safety Performance Function (SPF) prediction, then projecting the
EB-expected crashes into the after period to compare against what was observed.

`POST /v1/evaluation/before-after` takes treated sites — each with observed and
SPF-predicted crashes for the before and after periods plus the SPF
overdispersion `k` — and returns the safety-effectiveness index / crash
modification factor (`cmf`), its standard error and 95% CI, the percent change in
crashes, and whether the effect is significant at 95%.

```bash
curl -X POST "http://127.0.0.1:8080/v1/evaluation/before-after" \
  -H 'Content-Type: application/json' \
  -d '{"overdispersion": 0.5, "sites": [
        {"site_id":"A","observed_before":12,"observed_after":6,
         "predicted_before":10,"predicted_after":10}]}'
# -> cmf ~0.48 (a ~52% reduction), 95% CI excludes 1.0 (significant)
```

The `predicted_*` values must come from an SPF calibrated to the jurisdiction (they
carry traffic-volume and period-length changes between periods); the EB result is
only as sound as those predictions. This is decision-support screening, not an
official evaluation.

## Safety Program Builder (equity-weighted benefit-cost)

Given a pool of candidate projects, which ones should a budget actually fund? This
turns candidates into a **program** — the ranked, budget-constrained bundle an
agency submits for an **SS4A** (Safe Streets and Roads for All) or **HSIP**
(Highway Safety Improvement Program) application. It builds on the rest of the
stack: candidates can come straight from `/v1/countermeasures/*` (which supply the
treatment, its CMF, and the crashes reduced), be priced at the FHWA comprehensive
crash costs used in `/v1/grants`, and carry the SVI / Justice40 flags from
`/v1/equity`.

Each candidate is valued the HSIP way — the crashes it avoids, priced and
discounted over the treatment's service life — then screened for cost-effectiveness
(`min_benefit_cost_ratio`, default BCR ≥ 1). The eligible projects are ranked by
**equity-weighted benefit per dollar** (`present_value_benefit × (1 + svi_weight·SVI
+ disadvantaged_boost)` ÷ cost) and funded down the list until the budget runs out.
Set both weights to `0` to rank purely by benefit-cost; raise them to steer funding
toward socially vulnerable and disadvantaged communities.

`POST /v1/program/build` returns the funded set, the deferred set (with a reason —
over budget, capped, or below the BCR screen), program rollups (programmed cost,
present-value benefit, program BCR, crashes reduced, and how much of the money
reaches disadvantaged communities), and an SS4A/HSIP-shaped `export` ready to drop
into an application.

```bash
curl -X POST "http://127.0.0.1:8080/v1/program/build" \
  -H 'Content-Type: application/json' \
  -d '{"budget": 1500000, "svi_weight": 1.0, "disadvantaged_boost": 0.5, "candidates": [
        {"project_id":"A","segment_id":"S-1","countermeasure":"Road diet",
         "treatment_cost":500000,"annual_crashes_reduced":0.1,
         "svi_percentile":0.9,"disadvantaged":true},
        {"project_id":"B","treatment_cost":300000,
         "expected_annual_crashes":0.2,"cmf":0.5,"svi_percentile":0.3}]}'
# -> ranked, budget-constrained program + per-project SS4A/HSIP export rows
```

Selection is a transparent greedy knapsack (best value-per-dollar first, skipping a
project that does not fit so cheaper ones can still be funded) — a defensible
screening heuristic, not a guaranteed-optimal portfolio. The equity weighting is a
policy choice, and every project should still get a project-specific CMF, cost
estimate, and benefit-cost analysis before funds are programmed.

## Crash-Trend & Emerging-Hotspot Analytics

Where crashes *are* is a map; where they are **rising** is a warning. Given a
per-location yearly crash series, this reports a robust trend and classifies each
location into an emerging-hotspot taxonomy (inspired by the Getis-Ord / ESRI
framework), so a worsening corridor is separated from one that is merely always bad
or bouncing around. It uses two non-parametric statistics suited to short, noisy,
non-normal crash counts:

- **Mann-Kendall** — a monotonic trend test (direction + two-sided p-value), robust
  to outliers and tie-corrected.
- **Theil-Sen** — the median of all pairwise slopes, a crashes-per-year trend a
  single freak year cannot swing.

`POST /v1/trends/series` summarizes one location (trend, slope, year-over-year and
recent-vs-baseline change, and — given a `hot_threshold` — its category).
`POST /v1/trends/hotspots` classifies and ranks many locations, surfacing **new**
and **intensifying** hotspots first. There, "hot" is cross-sectional: for each year
a location is hot if its count is at or above the `hot_quantile` of that year's
counts (or an absolute `hot_threshold`). Categories: `new_hotspot`,
`intensifying_hotspot`, `persistent_hotspot`, `diminishing_hotspot`, `past_hotspot`,
`emerging`, `sporadic_hotspot`, `none`.

```bash
curl -X POST "http://127.0.0.1:8080/v1/trends/hotspots" \
  -H 'Content-Type: application/json' \
  -d '{"hot_quantile": 0.9, "rising_only": true, "locations": [
        {"location_id":"Main St","series":[2,3,5,8,12]},
        {"location_id":"Oak Ave","series":[14,13,14,15,13]},
        {"location_id":"2nd St","series":[9,7,5,3,1]}]}'
# -> Main St flagged new/intensifying; ranked ahead of the flat/falling corridors
```

The series is treated as evenly spaced in order; "hot" is relative to the locations
you submit, not an absolute safety judgment; and short, low-count series are noisy,
so an emerging flag is a screening signal to look closer, not a confirmed trend.

## Impact Dashboard

One rollup that answers "what is this service worth?" by synthesizing the
countermeasure, grant, and equity layers into the three numbers a public-good
safety program lives or dies by:

- **Crashes averted** — if the recommended FHWA countermeasures were applied across
  the High Injury Network, the crashes prevented per year and over the treatments'
  service life.
- **Investment targeted** — the construction dollars those treatments represent,
  the present value of the crashes they would avoid (FHWA comprehensive costs), and
  the resulting benefit-cost ratio.
- **Equity gaps** — how concentrated crashes are in disadvantaged communities
  (disparity ratios) and an estimate of how much of the avertable harm falls there.

`GET /v1/impact/summary` composes these from the same providers behind
`/v1/countermeasures`, `/v1/grants`, and `/v1/equity`. `service_life_years` and
`discount_rate` can be overridden; `top_n` / `min_fatal_crashes` scope the HIN
segments rolled up.

```bash
curl "http://127.0.0.1:8080/v1/impact/summary?top_n=500"
# -> headline + {prevention, equity, coverage}: crashes averted, $ targeted, BCR,
#    and the estimated disadvantaged share of avertable crashes
```

A public, dependency-free dashboard at **`/impact`** renders this summary as three
headline cards (crashes averted, investment targeted, equity) over the live API.

This is a **screening rollup, not an accomplishment ledger**: it estimates what the
recommended treatments *would* avert if built, using representative CMFs and crash
costs; real programs are budget-constrained (see
[the program builder](#safety-program-builder-equity-weighted-benefit-cost)), and
the equity split is an estimate from the network-wide disadvantaged crash share, not
a per-project join.

## Road Risk Advisory ("AQI for driving")

A public, five-level advisory that answers "how risky is driving here, right
now, compared to normal?" The level is a location's risk **percentile within its
own 168-hour weekly climatology**, so it shifts with time and place — a wet
Saturday 2 a.m. reads high, a quiet Wednesday noon reads low — instead of
saturating at "extreme" everywhere dense (which absolute crash-risk does, since
urban crash density is high around the clock).

| Level | Color | Percentile of the local week |
|---|---|---|
| Low | `#1a9850` | below 50th |
| Moderate | `#a6d96a` | 50th–70th |
| Elevated | `#fdae61` | 70th–85th |
| High | `#f46d43` | 85th–95th |
| Extreme | `#d7191c` | 95th and above |

The weekly reference comes from the raw model (the display overlay is normalised
and too saturated to discriminate); it is scored in one batched pass per point
and cached. Regions are ~two dozen metro bounding boxes (see `/v1/meta`).

### Serve the analysis (`/v1/advisory`)

| Method & path | Purpose |
|---|---|
| `GET /v1/advisory/point` | Advisory for a point (`mode=climatology\|live`, `day_of_week`/`hour`/`month`, or live `forecast_hours`/`provider`; `compare=true` adds now-vs-normal) |
| `GET /v1/advisory/region` | Advisory for a metro (`region=<id>` or `lat`+`lon`; same modes; live samples a grid) |
| `GET /v1/advisory/national` | All metros ranked by how elevated each is vs its own normal (`min_level`, JSON or `?format=geojson&geometry=point\|bbox`) |

```bash
# Point advisory now vs a normal Friday evening (live, with comparison)
curl "http://127.0.0.1:8080/v1/advisory/point?lat=34.0522&lon=-118.2437&mode=live&compare=true"

# A metro's climatological advisory for Friday 5pm
curl "http://127.0.0.1:8080/v1/advisory/region?region=los_angeles&day_of_week=5&hour=17"

# Nationwide snapshot as GeoJSON (metro centroids coloured by level)
curl "http://127.0.0.1:8080/v1/advisory/national?day_of_week=5&hour=17&format=geojson"
```

Each response carries a context-aware `message` and honest `caveats`; the scale,
percentile bands, and region catalog are discoverable under `meta.advisory` at
`/v1/meta`.

### Precompute a snapshot (offline)

```bash
conda run -n playground python scripts/build_advisory_snapshot.py --month 1 --day-of-week 5 --hour 17
```

Writes each region's weekly reference profile plus a ranked national snapshot
(JSON + GeoJSON) to `data/advisory/` — precomputing lets the API warm its cache
instead of paying the first-request cost.

### Methodology & caveats

- The level is **relative** — a percentile within the location's own typical
  week — not an absolute crash probability. `risk_score` (the raw 0–1 model
  value) is reported alongside for reference.
- Out-of-coverage or flat-climatology locations have no relative signal and fall
  back to an **absolute** scale (`advisory.basis == "absolute"`).
- Live mode depends on third-party weather providers; a partial provider outage
  is tolerated (the reading reflects the points that scored) and flagged.
- Regions are approximate metro bounding boxes for screening, **not** official
  MSA boundaries. The advisory is guidance, not a guarantee of safety.

## Proactive Alerts (watches)

Instead of polling the advisory, subscribe to it. A **watch** is an anonymous
subscription that a separate scheduled process evaluates, notifying you when risk
crosses your threshold. Crucially, the breach decision is **relative** — the same
percentile-within-its-own-normal basis as the advisory above — so an alert means
"unusually risky *for this place and time*", not just "a big city at rush hour"
(which would fire constantly). The citizen-facing `/alerts` page (served by the
app) is a point-and-click UI over these endpoints.

A watch has:

- a **kind** — `point`, `vru` (the pedestrian/cyclist layer at a point), `route`,
  `area` (bounding box), or `region` (a metro from the advisory catalog);
- a **threshold** — `low` / `moderate` / `high` / `extreme` (the relative level
  that triggers an alert);
- a **channel** — `poll` (status only, read via `GET`), `webhook` (an
  HMAC-signed `POST`), or `email` (needs a server SMTP relay);
- an optional **look-ahead** — `horizon_hours` (0–48): scan the forecast and
  alert *ahead* of time, reporting `lead_time_hours`;
- an optional **hazard overlay** — `params.context: true` (point watches only):
  breach on the work-zone/traffic-speed **hazard-adjusted** risk (the same
  screening overlay as `/v1/risk/point?context=true`) rather than the raw model
  score, so an alert can fire when a work zone or congestion pushes your location
  above its own normal. The alert carries a `context` block with the factors and
  the adjusted score;
- a **cooldown** — minimum minutes between notifications.

### Serve the subscription API (`/v1/watches`)

| Method & path | Purpose |
|---|---|
| `POST /v1/watches` | Create a watch; returns the watch plus a one-time `token` (and `webhook_secret` for webhooks) |
| `GET /v1/watches/{id}?token=…` | Status: last evaluated/level/breach/notification times (the poll channel) |
| `PATCH /v1/watches/{id}?token=…` | Pause or resume (`{"active": false}`) |
| `DELETE /v1/watches/{id}?token=…` | Delete the watch |

The `token` returned at creation is the **only** credential — it is shown once and
cannot be recovered, so store it. There is no account system.

```bash
# Alert me by email when Los Angeles is "high or above" relative to its own normal,
# looking up to 6 hours ahead.
curl -X POST "http://127.0.0.1:8080/v1/watches" \
  -H 'Content-Type: application/json' \
  -d '{"kind":"region","params":{"region_id":"los_angeles","horizon_hours":6},
       "threshold_level":"high","channel":"email","email":"you@example.com"}'

# Webhook watch for a commute route (HMAC-signed deliveries).
curl -X POST "http://127.0.0.1:8080/v1/watches" \
  -H 'Content-Type: application/json' \
  -d '{"kind":"route","params":{"waypoints":[[-118.24,34.05],[-118.40,34.02]]},
       "threshold_level":"high","channel":"webhook","webhook_url":"https://example.com/hook"}'

# Check a watch, then delete it (token from the create response).
curl "http://127.0.0.1:8080/v1/watches/<id>?token=<token>"
curl -X DELETE "http://127.0.0.1:8080/v1/watches/<id>?token=<token>"
```

### Operating the evaluator

The API never evaluates watches itself — run `scripts/evaluate_watches.py` on a
schedule (systemd timer/cron) or as a daemon (`--interval SECONDS`):

```bash
python scripts/evaluate_watches.py              # one sweep, evaluate + notify
python scripts/evaluate_watches.py --interval 300   # daemon: sweep every 5 min
```

systemd units are in [deploy/systemd/](deploy/systemd); the full runbook —
scheduling, SMTP/email config, monitoring, and failure modes — is in
[docs/OPERATIONS.md](docs/OPERATIONS.md).

### Methodology & caveats

- Breaches are **relative** to each location's own weekly normal; where there is
  no usable local normal the decision falls back to the absolute level (the alert
  payload carries `basis`). This is the same basis as the advisory above.
- Watches are **anonymous** and authorized only by the per-watch token. The API
  stores the submitted geometry and the webhook URL / email until the watch is
  deleted.
- Email delivery requires a configured SMTP relay; `GET /v1/meta` reports
  `watches.email_configured`. Without one, email watches still evaluate but log
  that delivery was skipped.
- Alerts are guidance, not a guarantee of safety, and live evaluation depends on
  third-party weather providers.

## Emergency Response & Evacuation

Evacuation support layered on the risk model: locate the nearest points of safety,
rank the safest way out under current or forecast conditions, and summarize a
metro's evacuation readiness.

Critical facilities (hospitals, fire stations, emergency shelters) live in
[data/reference/critical_facilities.json](data/reference/critical_facilities.json)
— a curated illustrative sample. Replace it with an authoritative feed
(HIFLD, OpenStreetMap) via `scripts/download_facilities.py`; the runtime reads a
processed parquet or the reference file (override with
`TRAFFIC_SAFETY_FACILITIES_PATH`).

### Serve the analysis (`/v1/emergency`)

| Method & path | Purpose |
|---|---|
| `GET /v1/emergency/nearest-facility` | Nearest hospitals/shelters/fire stations to a point (`kind`, `k`, `max_km`) with distance + bearing |
| `GET /v1/emergency/evacuate` | Rank the safest egress routes — `target=compass` (fan of headings) or `target=facilities` (toward nearby safe points); climatology or live (`forecast_hours` for storm scenarios); JSON or `?format=geojson` |
| `GET /v1/emergency/readiness` | Per-region readiness: typical conditions + facility coverage + a good/moderate/limited rating (`region=<id>` or `lat`+`lon`) |

```bash
# Nearest hospital to a point
curl "http://127.0.0.1:8080/v1/emergency/nearest-facility?lat=34.05&lon=-118.24&kind=hospital"

# Safest way out right now, storm 6h ahead, as GeoJSON routes
curl "http://127.0.0.1:8080/v1/emergency/evacuate?lat=34.05&lon=-118.24&mode=live&forecast_hours=6&format=geojson"

# Evacuate toward the nearest shelters instead of a compass fan
curl "http://127.0.0.1:8080/v1/emergency/evacuate?lat=34.05&lon=-118.24&target=facilities&facility_kind=emergency_shelter"

# A metro's evacuation readiness for Friday 5pm
curl "http://127.0.0.1:8080/v1/emergency/readiness?region=los_angeles&day_of_week=5&hour=17"
```

The `meta.emergency` block at `/v1/meta` lists the facility kinds, endpoints, and
readiness-rating definitions.

### Precompute a snapshot (offline)

```bash
conda run -n playground python scripts/build_emergency_snapshot.py --month 1 --day-of-week 5 --hour 17
```

Writes a national readiness table (JSON + GeoJSON), regions ranked least-ready
first, to `data/emergency/`.

### Methodology & caveats

- Facilities are a **curated illustrative sample** with approximate coordinates —
  swap in an authoritative feed before operational use.
- Distances are **straight-line** (great-circle), not drive time or an accessible
  route; egress routes are scored along a direct origin→destination line, not a
  real road network.
- Readiness is a **screening** estimate from typical (climatological) conditions
  and mapped coverage; use `/v1/advisory/region` for live conditions. It is
  decision support, not an operational evacuation plan.

## Open Data & Validation

The model/analysis outputs are published as an open catalog with upstream
provenance, bulk download in open formats, and tooling to validate data before
it is dropped in — plus the model's own calibration backtest.

### Dataset catalog & download (`/v1/datasets`)

| Method & path | Purpose |
|---|---|
| `GET /v1/datasets` | Catalog of open datasets (HIN, equity, grants, countermeasures, risk overlay, advisory + emergency snapshots, facilities) — formats, serving endpoints, and provenance resolved against [source_catalog.json](source_catalog.json) |
| `GET /v1/datasets/{id}` | One dataset with resolved source records |
| `GET /v1/datasets/{id}/download` | Bulk-download a materialized dataset (`?format=json\|geojson\|csv`) |

```bash
# Browse the catalog with provenance
curl "http://127.0.0.1:8080/v1/datasets"

# Download the critical-facilities dataset as CSV
curl "http://127.0.0.1:8080/v1/datasets/critical_facilities/download?format=csv"
```

Datasets served through query-scoped endpoints (e.g. the HIN by GEOID/bbox, the
risk overlay by bbox) are fetched through those endpoints; the download route
returns a `422` naming them rather than dumping an unbounded response.

### Validation (`/v1/validation`, `/v1/model/report`)

| Method & path | Purpose |
|---|---|
| `POST /v1/validation/data` | Validate records against a dataset schema — reports missing/type/range/allowed-value/duplicate/non-finite issues before you drop a file in |
| `GET /v1/model/report` | Model calibration & backtest (Brier score, reliability bins, expected calibration error) |
| `GET /v1/model/card` | Model card (Mitchell et al. 2019): model details, intended & out-of-scope use, metrics, data, ethics, caveats |
| `GET /v1/vru/card` | Model card for the pedestrian/cyclist (VRU) layer — same transparency document, scoped to that model |

```bash
# Vet a replacement facilities file before deploying it
curl -X POST "http://127.0.0.1:8080/v1/validation/data" \
  -H 'content-type: application/json' \
  -d '{"dataset":"critical_facilities","records":[{"id":"h1","name":"Test","kind":"hospital","lat":34.0,"lon":-118.0}]}'

# Read the model card before building on the risk scores
curl "http://127.0.0.1:8080/v1/model/card"
```

The **model card** is a structured transparency document: it states what the
model is and how it was trained (features, training/evaluation years,
discrimination metrics, decision thresholds), what it is and is **not** meant for,
its ethical considerations (crash-data reporting bias, equity), and its caveats.
It is composed live from the model bundle's own metadata, so it never drifts from
the deployed model.

**Calibrated probabilities.** Training fits a probability calibrator (isotonic or
Platt, whichever lowers expected calibration error — see
[src/calibration.py](src/calibration.py)) on the held-out evaluation split and
bakes it into the model bundle; the API applies it to every raw model score so a
reported `risk_score` reads as a trustworthy probability, not just a ranking. The
map is monotonic, so it leaves the relative advisory's percentiles unchanged and
only shifts the absolute score/level. Bundles trained before this (no baked-in
calibrator) serve the raw score unchanged. The model card declares which applies:
`model_details.probability_calibration` reports `calibrated` plus the `method`
(isotonic / Platt / none), so a consumer can see whether the probabilities it is
reading have been recalibrated. The vulnerable-road-user layer carries its own
baked-in calibrator the same way; `/v1/meta`'s `vru.probability_calibration`
reports it.

The `meta.datasets` and `meta.validation` blocks at `/v1/meta` list the catalog
size, formats, available validation schemas, and these endpoints.

### Notes & caveats

- CSV exports quote formula-leading cells (`= + - @`) to prevent spreadsheet
  formula injection.
- Provenance references resolve to `source_catalog.json`; verify each upstream
  source's license before redistribution.
- Validation is schema-level (types, ranges, allowed values, uniqueness) — it
  checks structure, not semantic accuracy.

## Unified Location Profile

`GET /v1/profile/point` answers "what do we know about driving safety here?" in a
single call, joining the subsystems above for one location:

| Field | Source |
|---|---|
| `advisory` | relative risk advisory from the cell's weekly climatology |
| `equity` | tract social vulnerability (SVI) + Justice40 status |
| `countermeasure` | nearest High Injury Network corridor (within `segment_radius_km`) + its best treatment |
| `nearest_facility` | closest hospital / shelter / fire station |

```bash
curl "http://127.0.0.1:8080/v1/profile/point?lat=34.05&lon=-118.24&day_of_week=5&hour=17"
```

Each field degrades to `null` when its dataset isn't loaded, so the profile is a
screening overview, not a site-specific assessment. The `meta.profile` block at
`/v1/meta` advertises it.

`POST /v1/profile/route` extends the same idea along a drive (waypoints or a
GeoJSON LineString): a route-risk summary (mean/max/level, riskiest stretch), a
corridor equity rollup sampled along the way, and the nearest facilities to the
trip ends.

```bash
curl -X POST "http://127.0.0.1:8080/v1/profile/route" \
  -H 'content-type: application/json' \
  -d '{"waypoints":[[-118.24,34.05],[-118.40,34.15]],"day_of_week":5,"hour":17}'
```

## Recommended Shape

The most practical nationwide design is a two-layer system:

- open-data baseline model for full-US coverage
- optional commercial enrichment layer for better short-horizon accuracy

The baseline model should be the system of record. That keeps us deployable even if we do not buy live traffic data on day one.

## Recommended Training Stack

- historical incidents: `US-Accidents` as the broad non-fatal incident corpus
- severe/fatal calibration: `NHTSA FARS`
- historical weather: `NOAA NCEI` hourly observations
- road geometry and topology: `TIGER/Line` plus optional `OpenStreetMap`
- traffic exposure: `FHWA HPMS` AADT and road class
- work zones and restrictions: `WZDx` where available
- optional historical traffic: `NPMRDS` for public agencies or `HERE` / `TomTom` / `INRIX`

## Spatial And Temporal Unit

Use `H3` as the core modeling unit, not raw crash points and not custom raster cells.

- spatial unit: H3 cells over the contiguous US, with Alaska/Hawaii handled separately
- temporal unit: hourly
- prediction target: `P(any reportable incident in the next hour in this cell)`
- secondary target: expected incident count in the next hour

This gives us a clean nationwide index for training, online feature generation, and map serving.

## Model Layout

Train two models:

1. `baseline_risk_model`
   Uses hour-of-week, month, holidays, road density, road class, historical incident intensity, and weather.

2. `live_adjustment_model`
   Uses live forecast weather, active incidents, work zones, and optional speed anomaly features from commercial traffic feeds.

The serving path should be:

- precompute baseline hourly risk surfaces
- apply online adjustments every 5 to 15 minutes
- publish tiles for the current timestamp and a small forecast horizon

## Overlay Strategy

We should not try to render every road segment individually first.

Start with:

- H3-based risk overlay converted to vector or raster tiles
- time slider or time-aware endpoint for `hour_of_week` and forecast timestamp

If we later buy segment-level feeds, we can add a road-segment overlay on top for highways and arterial roads.

## Why This Shape

This avoids the main nationwide trap: there is no clean, open, public, full-US, all-severity, fully geocoded crash census with strong real-time support. A pure official-data-only stack is not enough for a serious nationwide online risk layer.

The open stack gets us full-US coverage. The commercial layer improves freshness and short-horizon accuracy.

## Near-Term Build Plan

1. Normalize all historical data into `parquet` partitions keyed by `year/month`.
2. Build an H3 feature table with one row per `cell_id,timestamp_hour`.
3. Train a calibrated baseline model.
4. Add a weather-only online scorer.
5. Add optional live traffic connectors behind provider-specific adapters.
6. Serve an overlay tile endpoint.

## Development

Install the runtime and test dependencies, then run the test suite:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

CI (GitHub Actions, [.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the
suite on every push/PR. The trained model and overlay are build artifacts kept out
of git, so model-backed integration tests skip in CI (see `tests/conftest.py`) and
run locally where the artifacts are present.

### Container

```bash
docker build -t traffic-safety .
# Mount the build artifacts (model, overlay, processed data) the image doesn't bake in:
docker run -p 8080:8080 \
  -v "$PWD/models:/app/models" -v "$PWD/tiles:/app/tiles" \
  -v "$PWD/data/processed:/app/data/processed" traffic-safety
```

The image serves `uvicorn main:api` on port 8080 with a `/v1/health` healthcheck.
Without the mounts it still boots and serves the discovery, validation, and
reference endpoints; `/v1/health` reports `model_ready=false` until the model is
mounted.

### Alerting (watches)

Watches created via `/v1/watches` are evaluated by a separate scheduled process,
`scripts/evaluate_watches.py`, which scores each active watch and delivers alerts
on a breach:

```bash
python scripts/evaluate_watches.py              # one sweep, evaluate + notify
python scripts/evaluate_watches.py --interval 300   # daemon: sweep every 5 min
```

Run it on a timer/cron, or as a daemon. systemd units are in
[deploy/systemd/](deploy/systemd), and the full runbook — scheduling, SMTP/email
config, monitoring, and failure modes — is in
[docs/OPERATIONS.md](docs/OPERATIONS.md).

## Files In This Folder

- [main.py](src/main.py)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [DATA_SOURCES.md](DATA_SOURCES.md)
- [source_catalog.json](source_catalog.json)

## License

Released under the [MIT License](LICENSE). Note that the upstream data sources
(FARS, Census TIGER, CDC/ATSDR SVI, CEJST, NOAA, etc.) carry their own terms —
verify each source's license before redistributing derived data.
