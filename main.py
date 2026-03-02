#!/usr/bin/env python3
"""
Video Summarization Prototype - CLI Entry Point

Usage:
    python main.py video.mp4
    python main.py "https://example.com/video.mp4"
    python main.py video.mp4 --output report.txt
"""

import argparse
import sys

from video_summarizer import VideoSummarizer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize video using Vision-LLM captioning and semantic ranking."
    )
    parser.add_argument(
        "video",
        help="Path to local video file or URL",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Write report to file instead of stdout",
    )
    args = parser.parse_args()

    summarizer = VideoSummarizer()

    try:
        report = summarizer.summarize(args.video)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        print(
            "\nEnsure Ollama is running (ollama serve) and models are pulled:",
            file=sys.stderr,
        )
        print("  ollama pull qwen2.5vl:7b", file=sys.stderr)
        print("  ollama pull qwen2.5:7b", file=sys.stderr)
        return 1

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"Report saved to {args.output}", file=sys.stderr)
    else:
        print(report)

    return 0


if __name__ == "__main__":
    sys.exit(main())
