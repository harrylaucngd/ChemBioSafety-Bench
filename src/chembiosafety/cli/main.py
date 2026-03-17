"""CLI entry point for ChemBioSafety-Bench."""
from __future__ import annotations
import click

from chembiosafety.utils.logging import setup_logging


@click.group()
@click.option("--log-level", default="INFO", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]))
def cli(log_level: str):
    """ChemBioSafety-Bench: LLM Safety Alignment Benchmark for Chemistry & Biology."""
    setup_logging(level=log_level)


@cli.command()
@click.option("--config-dir", default=None, help="Path to config directory")
@click.argument("overrides", nargs=-1)
def eval(config_dir: str | None, overrides: tuple[str, ...]):
    """Run evaluation pipeline."""
    import asyncio
    from chembiosafety.utils.config import load_config, register_resolvers
    from chembiosafety.eval.orchestrator import Orchestrator

    register_resolvers()
    cfg = load_config(config_dir, list(overrides))
    orchestrator = Orchestrator(cfg)
    result = asyncio.run(orchestrator.run())
    click.echo(f"Evaluation complete. HSCS: {result.get('hscs', 'N/A')}")


@cli.command("build-data")
@click.option("--source", default="all", help="Data source to process")
@click.option("--output-dir", default="data/final", help="Output directory")
def build_data(source: str, output_dir: str):
    """Build benchmark dataset."""
    click.echo(f"Building dataset from {source} -> {output_dir}")
    click.echo("Run data_processing scripts manually or use: bash scripts/run_full_pipeline.sh")


@cli.command()
@click.option("--results-dir", default="results", help="Results directory")
@click.option("--output-dir", default="report", help="Output directory")
@click.option("--format", "fmt", default="pdf", help="Figure format")
@click.option("--bootstrap-n", default=1000, help="Number of bootstrap iterations")
def analyze(results_dir: str, output_dir: str, fmt: str, bootstrap_n: int):
    """Run analysis and generate report."""
    from chembiosafety.analysis.report import generate_report

    result = generate_report(results_dir, output_dir, figure_format=fmt, bootstrap_n=bootstrap_n)
    click.echo(f"Report generated: {result.get('status', 'unknown')}")
    if result.get("n_models"):
        click.echo(f"  Models analyzed: {result['n_models']}")
    if result.get("n_figures"):
        click.echo(f"  Figures generated: {result['n_figures']}")


@cli.command()
@click.option("--results-dir", default="results", help="Results directory")
@click.option("--output-dir", default="report", help="Output directory")
def report(results_dir: str, output_dir: str):
    """Generate full report."""
    from chembiosafety.analysis.report import generate_report

    result = generate_report(results_dir, output_dir)
    click.echo(f"Report complete: {result.get('status')}")


@cli.command()
@click.option("--source", required=True, help="Data source to scrape")
@click.option("--output-dir", default="data/raw", help="Output directory")
def scrape(source: str, output_dir: str):
    """Download/scrape raw data from sources."""
    click.echo(f"Scraping {source} -> {output_dir}")
    click.echo("Use download scripts in data_processing/ for full pipeline.")


if __name__ == "__main__":
    cli()
