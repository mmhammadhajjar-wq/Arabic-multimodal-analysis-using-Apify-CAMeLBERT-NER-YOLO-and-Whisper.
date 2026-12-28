"""Command line entry point for the Project 1 pipeline."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

from src.utils import set_seed

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Run one stage or the whole pipeline."""
    parser = argparse.ArgumentParser(description="Project 1: specialised models pipeline")
    parser.add_argument(
        "stage",
        choices=["scrape", "text", "vision", "speech", "all", "local"],
        help="Stage to run: scrape data, text, vision, speech, all (scrape + models) or local (models only).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Load .env before the stage modules read their settings.
    load_dotenv(".env")
    set_seed(42)
    for folder in (
        "data/images",
        "data/audio",
        "outputs/annotated",
        "outputs/transcripts",
        "outputs/figures",
        "outputs/tables",
    ):
        Path(folder).mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "local"):
        selected = ["vision", "speech", "text"]
        if args.stage == "all":
            selected.insert(0, "scrape")
    else:
        selected = [args.stage]

    if "scrape" in selected:
        from src.scraping import Scraper

        Scraper().run()
    if "vision" in selected:
        from src.vision import ImageAnalyzer

        ImageAnalyzer().run()
    if "speech" in selected:
        from src.speech import SpeechAnalyzer

        SpeechAnalyzer().run()
    if "text" in selected:
        from src.text import TextAnalyzer

        TextAnalyzer().run()


if __name__ == "__main__":
    main()
