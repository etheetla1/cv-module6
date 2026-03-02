"""
Video Summarization Prototype

Extracts keyframes, captions them with a Vision-LLM, ranks by narrative importance,
and outputs a full report with top-3 scenes.
"""

import base64
import io
import re
import tempfile
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import cv2
import ollama
import requests
from PIL import Image


class VideoSummarizer:
    """Summarizes video by extracting keyframes, captioning, and ranking scenes."""

    FRAME_INTERVAL_SEC = 5
    VISION_MODEL = "qwen2.5vl:7b"
    TEXT_MODEL = "qwen2.5:7b"
    TOP_N = 3

    def __init__(
        self,
        vision_model: Optional[str] = None,
        text_model: Optional[str] = None,
        frame_interval: int = FRAME_INTERVAL_SEC,
    ):
        self.vision_model = vision_model or self.VISION_MODEL
        self.text_model = text_model or self.TEXT_MODEL
        self.frame_interval = frame_interval

    def load_video(self, source: str) -> str:
        """
        Load video from local path or URL.
        Returns path to video file (local path or temp file for URLs).
        """
        parsed = urlparse(source)
        if parsed.scheme in ("http", "https"):
            return self._download_video(source)
        return source

    def _download_video(self, url: str) -> str:
        """Download video from URL to temp file."""
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
        except requests.RequestException as e:
            raise ValueError(f"Failed to download video from URL: {e}") from e

        suffix = Path(urlparse(url).path).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
            return f.name

    def extract_frames(self, video_path: str) -> list[tuple[float, Any]]:
        """
        Extract one frame every frame_interval seconds.
        Returns list of (timestamp_seconds, frame) tuples.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0  # fallback

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if total_frames > 0 else 0

        if duration_sec < self.frame_interval:
            cap.release()
            raise ValueError(
                f"Video too short ({duration_sec:.1f}s). Need at least {self.frame_interval}s."
            )

        frames: list[tuple[float, Any]] = []
        segment = 0

        while True:
            timestamp = segment * self.frame_interval
            if timestamp >= duration_sec:
                break

            frame_index = int(fps * timestamp)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = cap.read()

            if not ret or frame is None:
                break

            frames.append((timestamp, frame))
            segment += 1

        cap.release()

        if not frames:
            raise ValueError("No frames extracted from video.")

        return frames

    def _frame_to_base64(self, frame: Any) -> str:
        """Convert OpenCV BGR frame to base64 JPEG for Ollama."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def caption_frames(self, frames: list[tuple[float, Any]]) -> list[dict]:
        """
        Send each frame to Vision-LLM for captioning.
        Returns list of {timestamp, caption} dicts.
        """
        captions: list[dict] = []
        prompt = (
            "Describe the main action and narrative significance of this scene "
            "in 1-2 sentences."
        )

        for i, (timestamp, frame) in enumerate(frames):
            try:
                image_b64 = self._frame_to_base64(frame)
                response = ollama.chat(
                    model=self.vision_model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [image_b64],
                        }
                    ],
                )
                caption = (
                    response.message.content.strip()
                    if response.message
                    else "(No description)"
                )
                captions.append({"timestamp": timestamp, "caption": caption})
            except ollama.ResponseError as e:
                raise RuntimeError(
                    f"Vision model error (ensure Ollama is running and {self.vision_model} is pulled): {e}"
                ) from e

        return captions

    def rank_scenes(self, captions: list[dict]) -> list[dict]:
        """
        Use text LLM to rank scene importance (1-10).
        Returns captions with 'score' added, sorted by score descending.
        """
        if not captions:
            return []

        scene_text = "\n".join(
            f"{i+1}. {c['caption']}" for i, c in enumerate(captions)
        )
        prompt = (
            "The following are scene descriptions from a video. "
            "Assign a score from 1-10 on how critical each scene is to the overall story. "
            "Return only the scores as a comma-separated list, one score per scene, in order."
        )
        full_prompt = f"{prompt}\n\nScenes:\n{scene_text}"

        try:
            response = ollama.chat(
                model=self.text_model,
                messages=[{"role": "user", "content": full_prompt}],
            )
            raw = (
                response.message.content.strip()
                if response.message
                else ""
            )
        except ollama.ResponseError as e:
            raise RuntimeError(
                f"Text model error (ensure Ollama is running and {self.text_model} is pulled): {e}"
            ) from e

        scores = self._parse_scores(raw, len(captions))

        for i, cap in enumerate(captions):
            cap["score"] = scores[i] if i < len(scores) else 5

        return sorted(captions, key=lambda x: x["score"], reverse=True)

    def _parse_scores(self, raw: str, expected_count: int) -> list[int]:
        """Parse comma-separated scores from LLM response."""
        numbers = re.findall(r"\b([1-9]|10)\b", raw)
        scores = []
        for n in numbers[:expected_count]:
            try:
                scores.append(int(n))
            except ValueError:
                scores.append(5)
        while len(scores) < expected_count:
            scores.append(5)
        return scores[:expected_count]

    def generate_narrative_summary(self, top_scenes: list[dict]) -> str:
        """Generate a brief narrative summary from top scenes."""
        if not top_scenes:
            return ""

        scene_text = "\n".join(
            f"- {self._format_timestamp(s['timestamp'])}: {s['caption']}"
            for s in top_scenes
        )
        prompt = (
            "Given these key scenes from a video, write a 2-3 sentence narrative "
            "summary of what the video is about.\n\n"
            f"Key scenes:\n{scene_text}"
        )

        try:
            response = ollama.chat(
                model=self.text_model,
                messages=[{"role": "user", "content": prompt}],
            )
            return (
                response.message.content.strip()
                if response.message
                else ""
            )
        except ollama.ResponseError:
            return ""

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as MM:SS."""
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"

    def compile_report(
        self, ranked: list[dict], narrative: str
    ) -> str:
        """Format full report with top-3 timestamps, captions, scores, summary."""
        top = ranked[: self.TOP_N]
        lines = [
            "=" * 60,
            "VIDEO SUMMARY REPORT",
            "=" * 60,
            "",
            "TOP 3 KEY SCENES",
            "-" * 40,
        ]
        for i, s in enumerate(top, 1):
            ts = self._format_timestamp(s["timestamp"])
            score = s.get("score", "?")
            caption = s.get("caption", "")
            lines.append(f"\n{i}. {ts} (Score: {score}/10)")
            lines.append(f"   {caption}")

        lines.extend(
            [
                "",
                "-" * 40,
                "NARRATIVE SUMMARY",
                "-" * 40,
                narrative or "(Could not generate summary)",
                "",
                "=" * 60,
            ]
        )
        return "\n".join(lines)

    def summarize(self, source: str) -> str:
        """
        Full pipeline: load video, extract frames, caption, rank, compile report.
        """
        video_path = self.load_video(source)
        try:
            frames = self.extract_frames(video_path)
        finally:
            if video_path != source and Path(video_path).exists():
                Path(video_path).unlink(missing_ok=True)

        captions = self.caption_frames(frames)
        ranked = self.rank_scenes(captions)
        top = ranked[: self.TOP_N]
        narrative = self.generate_narrative_summary(top)
        return self.compile_report(ranked, narrative)
