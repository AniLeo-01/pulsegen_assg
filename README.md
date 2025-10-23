# PulseGen Assignment - Review Analysis Pipeline

An end-to-end pipeline for analyzing app reviews using LLM-powered topic discovery, clustering, and trend analysis.

## Overview

This pipeline processes app review data through five main stages:

1. **Data Collection**: Fetch raw reviews from AppFollow API
2. **Context Simplification**: Normalize reviews into clustering-friendly contexts using LLM
3. **Topic Analysis**: Discover, merge, and assign topics using embeddings + agent framework
4. **Catalog Post-processing**: Recluster topics into super topics for better analysis
5. **Trend Summary Generation**: Generate trend reports and visualizations from super topics

## Installation

```bash
# Install dependencies using uv
uv sync

# Or using pip
pip install -e .
```

## Configuration

Create a `.env` file in the project root with your credentials:

```
APPFOLLOW_API_TOKEN=your_api_token_here
APP_EXT_ID=your_app_external_id
OPENAI_API_KEY=your_openai_api_key
```

## Usage

### Run Full Pipeline

Process reviews for a date range through all stages:

```bash
python -m src.main --start-date 2024-06-01 --end-date 2024-06-30
```

### Run Individual Stages

#### Stage 1: Data Collection

```bash
python -m src.main --stage collect --start-date 2024-06-01 --end-date 2024-06-07
```

Fetches raw reviews from AppFollow API and saves them to `data/raw/`.

#### Stage 2: Context Simplification

```bash
python -m src.main --stage simplify --start-date 2024-06-01 --end-date 2024-06-07
```

Processes raw reviews using LLM to extract normalized contexts. Outputs saved to `data/processed/`.

#### Stage 3: Topic Analysis

```bash
python -m src.main --stage topics --day 2024-06-01
```

Discovers and assigns topics for a specific day using embeddings. Outputs saved to `data/topics/`.

#### Stage 4: Catalog Post-processing

```bash
python -m src.main --stage postprocess --threshold 0.82
```

Reclusters the global topic catalog into super topics using hierarchical clustering. Creates normalized outputs in `data/topics/_super/`.

**Options:**
- `--threshold`: Cosine similarity threshold for merging (default: 0.82)
- `--min-cluster-size`: Minimum cluster size (default: 1)

#### Stage 5: Trend Generation

```bash
python -m src.main --stage trends --start-date 2024-06-01 --end-date 2024-06-30
```

Generates trend reports from super topics. Outputs saved to `output/`:
- `trend_matrix_<start>_<end>.csv`: Wide format matrix
- `trend_matrix_<start>_<end>.json`: Long format with IDs
- `trend_topline_<start>_<end>.json`: Aggregated totals by topic

**Options:**
- `--include-zero-rows`: Include topics with zero counts

### Advanced Options

#### Skip Stages in Full Pipeline

```bash
# Skip data collection (use existing raw data)
python -m src.main --start-date 2024-06-01 --end-date 2024-06-30 --skip-collection

# Skip post-processing
python -m src.main --start-date 2024-06-01 --end-date 2024-06-30 --skip-postprocess

# Skip trend generation
python -m src.main --start-date 2024-06-01 --end-date 2024-06-30 --skip-trends
```

#### Custom Directories

```bash
python -m src.main \
  --raw-dir custom/raw \
  --processed-dir custom/processed \
  --topics-dir custom/topics \
  --start-date 2024-06-01 \
  --end-date 2024-06-30
```

## Output Structure

```
data/
  raw/                      # Raw reviews from API
    YYYY-MM-DD.json
  processed/                # Normalized contexts
    YYYY-MM-DD.context.jsonl
  topics/                   # Daily topic analysis
    _global_catalog.json    # All discovered topics
    YYYY-MM-DD.topics.json
    YYYY-MM-DD.assignments.jsonl
    YYYY-MM-DD.summary.json
    _super/                 # Reclustered super topics
      super_topics.json
      mapping_topic_to_super.json
      YYYY-MM-DD.topics.json
      YYYY-MM-DD.assignments.jsonl
      YYYY-MM-DD.summary.json

output/                     # Trend reports
  trend_matrix_<start>_<end>.csv
  trend_matrix_<start>_<end>.json
  trend_topline_<start>_<end>.json
```

## Pipeline Details

### Topic Discovery Process

1. **Daily Processing**: Each day's reviews are processed independently
2. **Embedding-based Clustering**: Uses OpenAI's text-embedding-3-large model
3. **Incremental Learning**: Topics discovered on day N are available for day N+1
4. **LLM-Powered Merging**: Similar topics are merged using GPT-4 mini for validation

### Super Topic Generation

- Hierarchical agglomerative clustering with cosine similarity
- Configurable threshold for merging (default: 0.82)
- Representative selection based on mean similarity
- Maintains mapping from original topics to super topics

### Trend Analysis

- T-30 to T rolling window (configurable)
- Daily frequency counts by super topic
- Handles missing days gracefully
- Multiple output formats (CSV, JSON)

## Testing

Individual test modules:
```bash
python3 tests/test_collector.py
python3 tests/test_context_simplifier.py
python3 tests/test_topic_clustering.py
python3 tests/test_postprocessing.py
python3 tests/test_trend_generator.py
```

## Architecture

### Key Components

- **DataCollectorAgent**: API client for AppFollow
- **ContextSimplifierAgent**: LLM-based review normalization
- **TopicPipeline**: Embedding-based topic discovery and assignment
- **CatalogRecluster**: Hierarchical clustering for super topics
- **SuperTrendReporter**: Time-series aggregation and reporting

### Design Principles

- **Modularity**: Each stage can run independently
- **Incremental Processing**: Daily outputs enable progressive analysis
- **Error Recovery**: Graceful handling of missing data
- **Reproducibility**: Deterministic clustering with fixed thresholds

## Performance Considerations

- Context simplification: ~50 reviews per batch
- Topic discovery: Processes days incrementally
- Embeddings: Batched requests to OpenAI API
- Post-processing: Single pass over catalog

## Troubleshooting

### Missing Environment Variables

Ensure `.env` file contains:
- `APPFOLLOW_API_TOKEN`
- `APP_EXT_ID`
- `OPENAI_API_KEY`

### No Data for Date Range

Check that:
1. Raw data exists in `data/raw/`
2. Date format is YYYY-MM-DD
3. API returned data for requested dates

### Post-processing Fails

Ensure:
1. Topic analysis has completed for at least one day
2. `_global_catalog.json` exists in `data/topics/`

### Trend Generation Fails

Verify:
1. Post-processing has completed
2. Super topics exist in `data/topics/_super/`
3. Date range contains available data

