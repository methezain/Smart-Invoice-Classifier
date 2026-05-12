"""CLI entry-point for Invoice Categorizer."""

import os
import sys
from pathlib import Path

import click

# Ensure project root is on sys.path so pipeline/predict imports work
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@click.group()
def cli():
    """Invoice Categorizer — ML Pipeline CLI."""


@cli.command()
@click.option("--raw-path", default=None, help="Path to raw JSON (overrides config).")
def data(raw_path):
    """Run data pipeline: ingest → label → clean → split."""
    from pipeline import run_data_pipeline
    run_data_pipeline(raw_path)


@cli.command()
def train():
    """Train model on local data splits."""
    from pipeline import run_training_pipeline
    run_training_pipeline()


@cli.command("predict")
@click.argument("input_json", type=click.Path(exists=True))
@click.option("-o", "--output", default="predictions.json")
def predict_cmd(input_json, output):
    """Predict labels for documents in INPUT_JSON."""
    import json
    from predict import predict as run_predict

    with open(input_json, encoding="utf-8") as f:
        records = json.load(f)
    results = run_predict(records)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    click.echo(f"Predictions → {output}")


@cli.command("predict-api")
@click.option("--api-url", default=None, help="Documents API URL.")
@click.option("--api-key", default=None, help="API key for x-api-key header.")
@click.option("-o", "--output", default="predictions_from_api.json")
@click.option("--page-size", default=100, type=int)
@click.option("--date-from", default="2000-01-01T00:00:00Z")
@click.option("--date-to", default="2026-12-31T23:59:59Z")
def predict_api(api_url, api_key, output, page_size, date_from, date_to):
    """Fetch from API → predict → save."""
    from predict import run_api_inference

    api_url = api_url or os.getenv("SUBIEKT_API_URL")
    api_key = api_key or os.getenv("SUBIEKT_API_KEY")

    if not api_url:
        raise click.ClickException("Missing API URL. Use --api-url or set SUBIEKT_API_URL.")
    if not api_key:
        raise click.ClickException("Missing API key. Use --api-key or set SUBIEKT_API_KEY.")

    run_api_inference(
        api_url, api_key, output_path=output,
        page_size=page_size, date_from=date_from, date_to=date_to,
    )


@cli.command("run-all")
@click.option("--raw-path", default=None, help="Path to raw JSON (overrides config).")
def run_all(raw_path):
    """Run full pipeline: data → train."""
    from pipeline import run_data_pipeline, run_training_pipeline
    run_data_pipeline(raw_path)
    run_training_pipeline()


if __name__ == "__main__":
    cli()
