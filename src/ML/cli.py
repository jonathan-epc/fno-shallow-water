"""Unified CLI entry point (`fno-sw`) for the FNO shallow-water surrogate package."""

from __future__ import annotations

import argparse
import runpy
import sys

SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "train": (
        "ML.scripts.train_model",
        "Train a single FNO model or the 12-case benchmark suite.",
    ),
    "tune": (
        "ML.scripts.run_hyperparameter_search",
        "Run Optuna Bayesian hyperparameter optimization.",
    ),
    "transfer": (
        "ML.scripts.run_transfer_learning",
        "Run cross-morphology transfer learning experiments.",
    ),
    "plot": (
        "ML.scripts.generate_plots",
        "Evaluate trained models and generate publication plots.",
    ),
    "process": (
        "simulation_data_processor",
        "Convert raw TELEMAC-2D .slf outputs into normalized HDF5 datasets.",
    ),
}


def _serve(extra_args: list[str]) -> None:
    """Launch the FastAPI inference server via uvicorn."""
    parser = argparse.ArgumentParser(
        prog="fno-sw serve",
        description="Start the FastAPI surrogate inference server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )
    args = parser.parse_args(extra_args)

    import uvicorn

    uvicorn.run(
        "website.app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `fno-sw` argument parser."""
    command_help = "\n".join(
        f"  {name:<10} {desc}" for name, (_, desc) in SUBCOMMANDS.items()
    )
    command_help += "\n  serve      Start the FastAPI surrogate inference server."

    parser = argparse.ArgumentParser(
        prog="fno-sw",
        description=(
            "Fourier Neural Operator (FNO) surrogate modeling CLI for 2D shallow water flow."
        ),
        epilog=f"Available commands:\n{command_help}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        choices=[*SUBCOMMANDS.keys(), "serve"],
        help="Subcommand to execute (pass --help after the subcommand for its options).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatch `fno-sw <command> [args...]` to the corresponding module."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    if not args_list or args_list[0] in {"-h", "--help"}:
        parser.parse_args(args_list or ["--help"])
        return

    command = args_list[0]
    remainder = args_list[1:]

    if command == "serve":
        _serve(remainder)
        return

    if command not in SUBCOMMANDS:
        parser.error(f"Unknown command: {command}")

    module_name, _ = SUBCOMMANDS[command]
    original_argv = sys.argv
    try:
        sys.argv = [f"fno-sw {command}", *remainder]
        runpy.run_module(module_name, run_name="__main__")
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
