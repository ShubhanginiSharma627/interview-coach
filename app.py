"""Streamlit web interface for the AI Interview Coach."""

import uuid

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from chains.video_coach import VideoFeedback, analyze_video_answer
from interview_coach import InterviewCoach

load_dotenv()

st.set_page_config(page_title="AI Interview Coach", page_icon="🎯", layout="wide")

VIDEO_RECORDER_HTML = """
<div style="font-family: sans-serif; border: 1px solid #333; border-radius: 10px; padding: 12px; background: #111; color: #eee;">
  <div style="display: flex; gap: 12px; align-items: center; margin-bottom: 10px; flex-wrap: wrap;">
    <button id="startBtn" style="padding: 8px 14px; border-radius: 6px; border: none; background: #e11d48; color: white; font-weight: 600; cursor: pointer;">● Start Recording</button>
    <button id="stopBtn" disabled style="padding: 8px 14px; border-radius: 6px; border: none; background: #475569; color: white; font-weight: 600; cursor: not-allowed;">■ Stop</button>
    <a id="downloadLink" style="display: none; padding: 8px 14px; border-radius: 6px; background: #16a34a; color: white; text-decoration: none; font-weight: 600;">⬇ Download Recording (.webm)</a>
    <span id="status" style="font-size: 13px; color: #94a3b8;">Camera ready (click Start Recording)</span>
  </div>
  <div style="display: flex; gap: 12px; flex-wrap: wrap;">
    <video id="preview" autoplay muted playsinline style="width: 320px; max-width: 100%; border-radius: 8px; background: #000;"></video>
    <video id="playback" controls playsinline style="width: 320px; max-width: 100%; border-radius: 8px; background: #000; display: none;"></video>
  </div>
</div>
<script>
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const downloadLink = document.getElementById("downloadLink");
  const statusEl = document.getElementById("status");
  const preview = document.getElementById("preview");
  const playback = document.getElementById("playback");

  let mediaRecorder;
  let recordedChunks = [];
  let stream;
  let timerInterval;
  let seconds = 0;

  startBtn.onclick = async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      preview.srcObject = stream;
      recordedChunks = [];

      const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp8,opus")
        ? "video/webm;codecs=vp8,opus"
        : "video/webm";

      mediaRecorder = new MediaRecorder(stream, { mimeType });
      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) recordedChunks.push(e.data);
      };
      mediaRecorder.onstop = () => {
        const blob = new Blob(recordedChunks, { type: "video/webm" });
        const url = URL.createObjectURL(blob);
        playback.src = url;
        playback.style.display = "block";
        downloadLink.href = url;
        downloadLink.download = "interview_answer.webm";
        downloadLink.style.display = "inline-block";
        statusEl.textContent = "Recorded! Click Download Recording, then upload it below.";
        stream.getTracks().forEach((t) => t.stop());
      };

      mediaRecorder.start();
      seconds = 0;
      statusEl.textContent = "Recording: 0s";
      timerInterval = setInterval(() => {
        seconds += 1;
        statusEl.textContent = `Recording: ${seconds}s`;
      }, 1000);

      startBtn.disabled = true;
      stopBtn.disabled = false;
      stopBtn.style.background = "#dc2626";
      stopBtn.style.cursor = "pointer";
      downloadLink.style.display = "none";
      playback.style.display = "none";
    } catch (err) {
      statusEl.textContent = "Camera/mic permission denied or unavailable: " + err.message;
    }
  };

  stopBtn.onclick = () => {
    clearInterval(timerInterval);
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    startBtn.disabled = false;
    stopBtn.disabled = true;
    stopBtn.style.background = "#475569";
    stopBtn.style.cursor = "not-allowed";
  };
</script>
"""


def _render_video_feedback(vf: VideoFeedback):
    """Render posture, confidence, and articulation feedback."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Posture", f"{vf.posture_score}/10")
    c2.metric("Confidence", f"{vf.confidence_score}/10")
    c3.metric("Articulation", f"{vf.articulation_score}/10")

    st.write(f"**Posture & Body Language:** {vf.posture_feedback}")
    st.write(f"**Confidence & Presence:** {vf.confidence_feedback}")
    st.write(f"**Articulation & Pacing:** {vf.articulation_feedback}")

    if vf.filler_words:
        st.write(f"**Filler Words Detected:** {', '.join(vf.filler_words)}")
    if vf.actionable_tips:
        st.write("**Delivery Tips:**")
        for tip in vf.actionable_tips:
            st.write(f"- {tip}")


def _handle_submitted_answer(answer_text: str, video_feedback: VideoFeedback | None = None):
    """Submit an answer (text or transcribed video) and update chat state."""
    user_msg = {"role": "user", "content": answer_text}
    if video_feedback is not None:
        user_msg["video_feedback"] = video_feedback
    st.session_state.messages.append(user_msg)

    result = st.session_state.coach.submit_answer(
        st.session_state.session_id,
        answer_text,
    )

    if result.get("is_complete"):
        st.session_state.interview_complete = True
        report = st.session_state.coach.generate_report(st.session_state.session_id)

        report_content = f"""
## Interview Complete! 🎉

**Overall Score: {report.overall_score}/10**
**Recommendation: {report.recommendation.upper()}**

### Summary
{report.summary}

### Strengths
{chr(10).join('- ' + s for s in report.strengths)}

### Areas to Improve
{chr(10).join('- ' + a for a in report.areas_to_improve)}

### Suggested Topics to Study
{chr(10).join('- ' + t for t in report.suggested_topics_to_study)}
"""
        st.session_state.messages.append({
            "role": "assistant",
            "content": report_content,
            "feedback": result["feedback"],
        })
    else:
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["next_question"],
            "feedback": result["feedback"],
        })

    st.rerun()


if "coach" not in st.session_state:
    st.session_state.coach = None
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "interview_complete" not in st.session_state:
    st.session_state.interview_complete = False

with st.sidebar:
    st.header("🎯 Interview Setup")

    position = st.text_input("Position", "Senior Python Developer")
    level = st.selectbox("Level", ["junior", "mid", "senior", "staff"])
    interview_type = st.selectbox(
        "Type",
        ["technical", "behavioral", "system_design"],
    )

    job_desc = st.text_area(
        "Job Description (optional)",
        placeholder="Paste job description for targeted questions...",
    )

    uploaded_resume = st.file_uploader(
        "Upload Resume (optional)",
        type=["pdf", "docx", "txt"],
    )

    num_questions = st.slider("Number of Questions", 3, 10, 5)

    if st.button("Start Interview", type="primary"):
        st.session_state.coach = InterviewCoach(
            job_description=job_desc if job_desc else None,
            resume_bytes=uploaded_resume.getvalue() if uploaded_resume else None,
            resume_filename=uploaded_resume.name if uploaded_resume else "resume.pdf",
            interview_type=interview_type,
            level=level,
            position=position,
            max_questions=num_questions,
        )
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.interview_complete = False

        topics = [
            "core skills",
            "system design",
            "problem solving",
            "experience",
            "culture fit",
        ]
        welcome = st.session_state.coach.start_interview(
            st.session_state.session_id,
            topics[:num_questions],
        )
        st.session_state.messages.append({"role": "assistant", "content": welcome})
        st.rerun()

st.title("🎯 AI Interview Coach")

if st.session_state.coach is None:
    st.info("👈 Configure your interview in the sidebar and click 'Start Interview'")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if "video_feedback" in message:
                with st.expander("🎥 Video Delivery Coaching (Posture, Confidence & Articulation)", expanded=True):
                    _render_video_feedback(message["video_feedback"])
            if "feedback" in message:
                with st.expander("View Technical Feedback"):
                    fb = message["feedback"]
                    st.metric("Score", f"{fb.score}/10")
                    st.write(f"**Understanding:** {fb.understanding}")
                    if fb.improvements:
                        st.write("**Tips:**")
                        for tip in fb.improvements:
                            st.write(f"- {tip}")

    if not st.session_state.interview_complete:
        with st.expander("🎥 Record Video Answer (Posture, Confidence & Articulation Coach)"):
            components.html(VIDEO_RECORDER_HTML, height=340)
            uploaded_video = st.file_uploader(
                "Upload your recorded video answer (.webm, .mp4, .mov)",
                type=["webm", "mp4", "mov"],
                key="video_answer_uploader",
            )
            if uploaded_video is not None and st.button(
                "Analyze Video & Submit Answer",
                type="primary",
            ):
                session = st.session_state.coach.sessions[st.session_state.session_id]
                mime_map = {
                    "webm": "video/webm",
                    "mp4": "video/mp4",
                    "mov": "video/quicktime",
                }
                ext = uploaded_video.name.rsplit(".", 1)[-1].lower()
                mime_type = mime_map.get(ext, "video/webm")

                with st.spinner("Analyzing posture, confidence, articulation, and answer..."):
                    vf = analyze_video_answer(
                        video_bytes=uploaded_video.getvalue(),
                        mime_type=mime_type,
                        question=session.current_question,
                    )
                _handle_submitted_answer(vf.transcript, video_feedback=vf)

        if prompt := st.chat_input("Your answer (or use the Video Recorder above)..."):
            _handle_submitted_answer(prompt)
    else:
        st.success("Interview complete! Check the report above.")
        if st.button("Start New Interview"):
            st.session_state.coach = None
            st.session_state.session_id = None
            st.session_state.messages = []
            st.session_state.interview_complete = False
            st.rerun()
