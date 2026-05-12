# Invoice Categorizer

ML pipeline that classifies financial documents into 6 categories based on document metadata and financial signals.

**PRIVATE & CONFIDENTIAL** — Training data contains proprietary financial records and is excluded from this repository.

## Categories

| Label | Description |
|-------|-------------|
| Inventory_Purchase | Purchase invoices for inventory/stock |
| Payment | Receipts and payment confirmations |
| Operating_Cost | Operational expenses (utilities, services, etc.) |
| Sales | Sales invoices and proforma invoices |
| Stock_Movement | Warehouse receipts and releases |
| Sales_Return | Returned sales documents |

## Project Structure

```
pipeline.py         # Data + training pipeline (label, clean, split, train, evaluate)
inference.py        # Standalone inference module (deployment-ready, no training deps)
predict.py          # Prediction with pipeline.py dependency
run.py              # CLI entry-point (click)
config.yaml         # All configuration (features, model params, paths)
models/             # Trained artifacts (classifier + label encoder + metrics)
```

## Usage

### Training

```bash
python run.py data              # ingest -> label -> clean -> split
python run.py train             # train -> evaluate -> save
python run.py run-all           # both steps
```

### Prediction

```bash
python run.py predict input.json -o output.json
```

### Deployment

Minimal files needed for production inference:

```
inference.py, config.yaml, models/
```

```python
from inference import predict
labelled = predict(raw_records)  # returns records with "label" and "label_source"
```

## Model

- **Algorithm**: Random Forest (bagging, 70 trees, max depth 10)
- **Features**: 20 numerical (financial amounts, ratios) + 9 categorical (document type, currency, etc.) + 5 derived
- **Test accuracy**: 99.4% (without type/subType) | 99.9% (with type/subType)

## Setup

```bash
pip install -r requirements.txt
```
