# AIP-01 Inference Latency Spike Analysis Pipeline
**Student:** Marc Jorge C. Dagook | **ID:** 25-0518  
**Course:** Electronics Engineering — Technological University of the Philippines, Manila

---

## Overview

An automated, Object-Oriented Python data pipeline that ingests, cleans, and statistically analyzes inference latency benchmark records from proprietary AI models. The pipeline applies a unique programmatic filter (`is_open_source == False`) to isolate 128 proprietary model records from a 320-record dataset, then computes descriptive statistics, skewness, IQR-based outlier detection, Pearson correlation, and comparative group analysis using NumPy.

Five automated visualizations are generated — three static plots and two animated GIFs — and saved to the `outputs/` folder.

---

## Project Structure

```
AIP-01_Dagook_250518/
├── main.py                  # Entry point — runs the full pipeline
├── pipeline/
│   └── analyzer.py          # OOP pipeline class (5 methods)
├── data/
│   ├── dataset_original.csv # Filtered raw records (post unique filter)
│   └── dataset_cleaned.csv  # Final clean records used for analysis
├── outputs/
│   ├── plot1_histogram.png
│   ├── plot2_boxplot.png
│   ├── plot3_heatmap.png
│   ├── animation1_rolling_mean.gif
│   └── animation2_scatter_cluster.gif
├── requirements.txt
└── README.md
```

---

## Dataset

- **Source:** AIP-01 Inference Latency Benchmark dataset
- **Total records:** 320
- **Unique filter:** `is_open_source == False` → **128 proprietary model records**
- **After cleaning:** 128 clean records (0 nulls removed, 0 duplicates removed)

### Key Variables

| Variable | Description |
|---|---|
| `avg_latency_ms` | Average inference latency in milliseconds |
| `score` | Composite benchmark performance score |
| `cost_per_1k_tokens` | Inference cost per 1,000 tokens (USD) |
| `parameter_size_B` | Model parameter count in billions |
| `latency_spike_index` | Computed: `avg_latency_ms × parameter_size_B` |

---

## Pipeline Stages

| Stage | Description |
|---|---|
| 1 — Ingestion | Loads raw dataset, applies unique filter, saves to `data/` |
| 2 — Cleaning | Removes nulls and duplicates, saves clean CSV |
| 3 — Statistical Analysis | Descriptive stats, skewness, IQR outlier detection, Pearson correlation, Low vs High Latency group comparison |
| 4 — Static Visualizations | Histogram, boxplot, heatmap saved as `.png` |
| 5 — Animated Visualizations | Rolling mean and scatter cluster animations saved as `.gif` |

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/AIP-01_Dagook_250518.git
cd AIP-01_Dagook_250518
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:
- **Windows:** `.venv\Scripts\activate`
- **Mac/Linux:** `source .venv/bin/activate`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the pipeline

```bash
python main.py
```

Output files will be saved to the `outputs/` folder.

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
```

Install via:

```bash
pip install numpy pandas matplotlib seaborn
```

---

## Sample Output

```
=================================================================
  AIP-01 Inference Latency Spike Analysis Pipeline
  Student: Marc Jorge C. Dagook | ID: 25-0518
=================================================================
[1/5] INGESTING DATA...
  Loaded 320 total records.
  Unique Filter: is_open_source == False (proprietary models only)
  Records after filter: 128

[2/5] CLEANING DATA...
  Duplicates removed: 0
  Null rows removed: 0
  Clean records remaining: 128

[3/5] PERFORMING STATISTICAL ANALYSIS...
  avg_latency_ms     mean=1433.69  std=850.46  var=723284.39
  score              mean=54.88    std=15.19   var=230.71
  latency_spike_index skew=5.6543  outliers=21

[4/5] GENERATING STATIC VISUALIZATIONS...
  Saved: outputs/plot1_histogram.png
  Saved: outputs/plot2_boxplot.png
  Saved: outputs/plot3_heatmap.png

[5/5] GENERATING ANIMATED VISUALIZATIONS...
  Saved: outputs/animation1_rolling_mean.gif
  Saved: outputs/animation2_scatter_cluster.gif
=================================================================
  PIPELINE COMPLETE — check your outputs/ folder!
=================================================================
```

---

## Key Findings

- Mean average latency: **1,433.69 ms** (std: 850.46)
- `latency_spike_index` is heavily right-skewed (skew = 5.65) with **21 outliers**, driven by large-parameter models
- High Latency group had larger models on average (**115.91B** params) vs Low Latency (**89.31B** params)
- High Latency models scored higher on benchmarks (**57.32**) vs Low Latency (**52.45**), revealing a quality-speed tradeoff
- Token cost did **not** correlate strongly with latency, suggesting proprietary pricing reflects more than speed alone

---

## Author

**Marc Jorge C. Dagook**  
Department of Electronics Engineering  
Technological University of the Philippines, Manila  
Student ID: 25-0518
