"""Command-line tools for LEAGLE and DSpark training."""

from importlib.metadata import version as pkg_version

import typer

from speculators.cli.generate_offline_data import generate_offline_data_command
from speculators.cli.prepare_data import prepare_data
from speculators.cli.regenerate_responses import regenerate_responses
from speculators.cli.train import train_command

__all__ = ["app"]

app = typer.Typer(
    name="speculators",
    help="Speculators - speculative decoding for vLLM",
    no_args_is_help=True,
)


def _version_callback(value: bool):
    if value:
        typer.echo(f"speculators version: {pkg_version('speculators')}")
        raise typer.Exit


@app.callback()
def _main(
    version: bool = typer.Option(
        None,
        "--version",
        callback=_version_callback,
    ),
):
    pass


app.command(rich_help_panel="Pipeline")(prepare_data)
app.command(rich_help_panel="Pipeline")(regenerate_responses)

# These commands share their argument parsers with standalone entrypoints.
for name, command in (
    ("generate-offline-data", generate_offline_data_command),
    ("train", train_command),
):
    app.command(
        name=name,
        rich_help_panel="Pipeline",
        context_settings={
            "allow_extra_args": True,
            "allow_interspersed_args": False,
            "ignore_unknown_options": True,
            "help_option_names": [],
        },
    )(command)
