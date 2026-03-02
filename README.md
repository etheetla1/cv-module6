# Video Summarization Prototype

Use Large Language Models to evaluate video importance based on human-aligned semantics and general knowledge.

## Overview

This prototype extracts keyframes from a video, captions them with a Vision-Language model (Qwen2.5-VL), ranks scenes by narrative importance using a text LLM, and outputs a full report with the top 3 most critical scenes.

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.com/download) installed and running

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Pull Ollama models

```bash
# Vision model for frame captioning
ollama pull qwen2.5vl:7b

# Text model for semantic ranking
ollama pull qwen2.5:7b
```

### 3. Ensure Ollama is running

```bash
ollama serve
```

## Usage

```bash
# Local video file
python main.py video.mp4

# Video from URL
python main.py "https://example.com/video.mp4"

# Save report to file
python main.py video.mp4 --output report.txt
```

## Output

The tool produces a full report including:

- Top 3 timestamps (MM:SS format)
- Scene captions for each
- Importance scores (1-10)
- Brief narrative summary of the video

## Project Structure

```
cv-module6/
├── requirements.txt
├── README.md
├── main.py              # CLI entry point
└── video_summarizer.py  # Core logic
```
