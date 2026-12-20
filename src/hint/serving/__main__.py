"""Start HINT after selecting the inference preset and visible GPUs."""
import argparse
import os
from pathlib import Path

from hint.core.config_loader import load_reasoning_config


def main():
    parser = argparse.ArgumentParser(prog="python -m hint.serving", description="Serve the HINT agent over HTTP.")
    parser.add_argument("--config", type=Path, required=True, help="Inference YAML.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    path = args.config.expanduser().resolve()
    os.environ["REASONING_AGENT_CONFIG"] = str(path)
    deploy = load_reasoning_config(path).get("deploy", {})
    if "cuda_visible_devices" in deploy:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(deploy["cuda_visible_devices"]))

    # The API module initializes the models on import.
    from hint.serving.api_server import main as serve
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
