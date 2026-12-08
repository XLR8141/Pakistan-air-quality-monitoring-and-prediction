"""Download a CSV dataset from a caller-provided HTTP(S) URL."""

import argparse
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen


DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "pakistan_10cities_engineered.csv"
)


def download_csv(url: str, output: Path = DEFAULT_OUTPUT) -> Path:
    """Download a CSV from an HTTP(S) URL and return its destination path."""
    if urlparse(url).scheme not in {"http", "https"}:
        raise ValueError("The dataset URL must use HTTP or HTTPS.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=30) as response:
        output.write_bytes(response.read())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="HTTP(S) URL of a CSV dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"destination path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    try:
        destination = download_csv(args.url, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Downloaded dataset to {destination}")


if __name__ == "__main__":
    main()
