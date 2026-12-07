"""Multimodal video analysis for posture, confidence, and articulation coaching."""

import os
import tempfile
from pathlib import Path
from typing import List

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import settings


class VideoFeedback(BaseModel):
    """Structured delivery and communication feedback from a video answer."""

    transcript: str = Field(
        description="Accurate transcript of what the candidate said in the video"
    )
    posture_score: int = Field(
        ge=1,
        le=10,
        description="Score 1-10 for posture, eye contact, framing, and body language",
    )
    posture_feedback: str = Field(
        description="Specific observations on posture, eye contact, and camera presence"
    )
    confidence_score: int = Field(
        ge=1,
        le=10,
        description="Score 1-10 for vocal confidence, composure, and energy",
    )
    confidence_feedback: str = Field(
        description="Specific observations on confidence, tone, and composure"
    )
    articulation_score: int = Field(
        ge=1,
        le=10,
        description="Score 1-10 for speech clarity, pacing, and articulation",
    )
    articulation_feedback: str = Field(
        description="Specific observations on clarity, pacing, and filler words"
    )
    filler_words: List[str] = Field(
        default_factory=list,
        description="List of filler words or phrases detected (e.g., um, uh, like)",
    )
    strengths: List[str] = Field(
        description="Top delivery strengths observed in the video"
    )
    actionable_tips: List[str] = Field(
        description="Concrete tips to improve posture, confidence, and articulation"
    )


def _get_genai_client() -> genai.Client:
    """Create a Google GenAI client using environment or settings API key."""
    api_key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or settings.gemini_api_key
        or settings.google_api_key
    )
    return genai.Client(api_key=api_key) if api_key else genai.Client()


def analyze_video_answer(
    video_bytes: bytes,
    mime_type: str,
    question: str,
    model: str = settings.model_name,
) -> VideoFeedback:
    """Analyze a recorded video answer for posture, confidence, and articulation."""
    client = _get_genai_client()

    prompt = f"""You are an executive communication and interview delivery coach.

Watch and listen to the candidate's recorded video answer to this interview question:
Question: {question}

Provide:
1. An accurate transcript of what the candidate said.
2. Detailed, constructive coaching on:
   - Posture & body language (eye contact with camera, framing, slouching, fidgeting, gestures)
   - Confidence (vocal steadiness, energy, composure, hesitation)
   - Articulation (clarity, pacing, enunciation, filler words like "um", "uh", "like", "you know")
3. Specific strengths and concrete, actionable tips they can apply on the very next question.
"""

    inline_limit_bytes = 18 * 1024 * 1024
    uploaded_file = None

    try:
        if len(video_bytes) <= inline_limit_bytes:
            video_part = types.Part.from_bytes(
                data=video_bytes,
                mime_type=mime_type,
            )
            contents = [video_part, prompt]
        else:
            suffix = ".webm" if "webm" in mime_type else ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name
            try:
                uploaded_file = client.files.upload(file=tmp_path)
                contents = [uploaded_file, prompt]
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VideoFeedback,
            ),
        )
        return VideoFeedback.model_validate_json(response.text)
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass
