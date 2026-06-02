# MLOps Signal Pipeline

A minimal, reproducible MLOps batch job that ingests OHLCV data, computes a
rolling-mean signal, and emits structured metrics — runnable locally or inside
Docker with a single command.

---

## Repository layout

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # 10,000-row OHLCV dataset
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md
```

---

## Local run

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
pip install -r requirements.txt
```

### Execute

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The pipeline will:
1. Print the final metrics JSON to **stdout**
2. Write `metrics.json` to disk
3. Write detailed logs to `run.log`

---

## Docker build & run

```bash
# Build
docker build -t mlops-task .

# Run (uses defaults baked into CMD)
docker run --rm mlops-task
```

Exit code `0` = success, non-zero = failure.

To override paths (e.g. mount external files):

```bash
docker run --rm \
  -v $(pwd)/data.csv:/app/data.csv \
  -v $(pwd)/config.yaml:/app/config.yaml \
  mlops-task \
  python run.py \
    --input    data.csv \
    --config   config.yaml \
    --output   metrics.json \
    --log-file run.log
```

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                              |
|-----------|---------|------------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility   |
| `window`  | int     | Rolling-mean window size (rows)         |
| `version` | string  | Pipeline version tag in output metrics  |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Signal logic

| Condition                  | Signal |
|----------------------------|--------|
| `close > rolling_mean`     | 1      |
| `close <= rolling_mean`    | 0      |

The first `window - 1` rows produce a `NaN` rolling mean and are **excluded**
from signal computation and `rows_processed`. This is by design: partial windows
are not meaningful for this strategy.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4999,
  "latency_ms": 14,
  "seed": 42,
  "status": "success"
}
```

**Error output shape:**

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: [...]",
  "latency_ms": 3
}
```

---

## Reproducibility

- `numpy.random.seed(seed)` is set on every run before any computation.
- All processing is deterministic (no shuffling, no random sampling).
- Given identical `data.csv` + `config.yaml`, the output is always the same.

---

## Observability

| Artifact       | Contents                                                          |
|----------------|-------------------------------------------------------------------|
| `run.log`      | Timestamped INFO/DEBUG entries covering every pipeline stage      |
| `metrics.json` | Machine-readable summary — always written (success **and** error) |
| stdout         | Final metrics JSON printed at job completion                      |
