import time

import requests
import streamlit as st

BACKEND = "http://localhost:8067"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="wide")

# ── Session state defaults ────────────────────────────────────────────────────
_DEFAULTS = {
    "session_id":   None,
    "videos":       [],      # items from /upload response
    "images":       [],
    "chat":         [],      # {"role", "content", "command"?, "output_id"?}
    "downloads":    {},      # output_id -> (bytes, filename)
    "latest_output_id":   None,   # output_id of the most recent successful edit
    "latest_output_name": None,
    "tmpl_job_id":        None,   # active Auto-Enhance Template job
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset():
    for k, v in _DEFAULTS.items():
        st.session_state[k] = v if not isinstance(v, (list, dict)) else type(v)()


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def backend_error(e: requests.HTTPError) -> str:
    try:
        return e.response.json().get("detail", e.response.text)
    except Exception:
        return e.response.text


# ── Auto-Enhance Template tab ───────────────────────────────────────────────────
_STEP_ICON = {"pending": "⚪", "running": "⏳", "done": "✅", "skipped": "➖", "error": "❌"}


def render_template_tab():
    st.markdown("## ✨ Auto-Enhance Template")
    st.caption(
        "One-click pipeline: upscale & enhance → noise reduction → subtitle generation "
        "& embedding → AI topic extraction → brand logo → fade in/out → quality metrics "
        "→ final render. Independent of the chat editor."
    )

    up = st.file_uploader(
        "Upload a video to enhance",
        type=["mp4", "mov", "avi", "mkv", "webm", "m4v"],
        key="tmpl_upload",
    )
    if up is not None and st.button("🚀 Run pipeline", type="primary", key="tmpl_run"):
        with st.spinner("Starting pipeline…"):
            try:
                r = requests.post(
                    f"{BACKEND}/template/run",
                    files=[("file", (up.name, up.getvalue(), "application/octet-stream"))],
                    timeout=120,
                )
                r.raise_for_status()
                st.session_state.tmpl_job_id = r.json()["job_id"]
                st.rerun()
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach backend — is `uvicorn main:app --port 8067` running?")
            except requests.HTTPError as e:
                st.error(f"Failed to start: {backend_error(e)}")

    job_id = st.session_state.get("tmpl_job_id")
    if not job_id:
        return

    try:
        resp = requests.get(f"{BACKEND}/template/status/{job_id}", timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        st.error(f"Could not fetch status: {e}")
        if st.button("Start over", key="tmpl_reset_err"):
            st.session_state.tmpl_job_id = None
            st.rerun()
        return

    status = data["status"]
    st.progress(data["progress"], text=f"Status: {status}")
    for step in data["steps"]:
        line = f"{_STEP_ICON.get(step['status'], '⚪')} **{step['label']}**"
        if step["detail"]:
            line += f" — {step['detail']}"
        st.markdown(line)

    if status == "error":
        st.error(f"Pipeline failed: {data.get('error')}")
        if st.button("Start over", key="tmpl_reset_fail"):
            st.session_state.tmpl_job_id = None
            st.rerun()
        return

    if status in ("queued", "running"):
        time.sleep(1.5)
        st.rerun()
        return

    # ── Completed ──
    st.success("Pipeline complete!")

    if data.get("topic"):
        st.markdown(f"**Topic:** {data['topic']}")
    if data.get("summary"):
        st.caption(data["summary"])
    if data.get("brand_name"):
        st.markdown(f"**Brand:** {data['brand_name']}")
    if data.get("keywords"):
        st.markdown("**Keywords:** " + ", ".join(data["keywords"]))

    col_v, col_l = st.columns([2, 1])
    with col_v:
        try:
            v = requests.get(f"{BACKEND}/template/result/{job_id}", timeout=180)
            v.raise_for_status()
            st.video(v.content)
            st.download_button(
                "⬇ Download enhanced video", v.content,
                file_name=f"enhanced_{job_id[:8]}.mp4", mime="video/mp4",
                key="tmpl_dl",
            )
        except Exception as e:
            st.warning(f"Could not load result video: {e}")
    with col_l:
        if data.get("logo_available"):
            try:
                lg = requests.get(f"{BACKEND}/template/logo/{job_id}", timeout=60)
                lg.raise_for_status()
                st.image(lg.content, caption="Generated logo", use_container_width=True)
            except Exception:
                st.caption("Logo unavailable.")
        else:
            st.caption("No logo generated (set OPENAI_API_KEY to enable).")

    m = data.get("metrics", {})
    if m.get("before") and m.get("after"):
        b, a = m["before"], m["after"]
        st.markdown("**Quality metrics (before → after)**")
        st.table({
            "Metric": ["Resolution", "FPS", "Bitrate", "Size (MB)", "Duration"],
            "Before": [b.get("resolution"), b.get("fps"), b.get("bitrate"), b.get("size_mb"), b.get("duration")],
            "After":  [a.get("resolution"), a.get("fps"), a.get("bitrate"), a.get("size_mb"), a.get("duration")],
        })

    if st.button("Start over", key="tmpl_reset_done"):
        st.session_state.tmpl_job_id = None
        st.rerun()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎬 AI Video Editor")
    st.caption("Multi-file editing powered by a local LLM + FFmpeg.")
    st.divider()

    uploader_label = (
        "Add more files to session"
        if st.session_state.session_id
        else "Upload videos or images"
    )
    uploaded_files = st.file_uploader(
        uploader_label,
        type=["mp4", "mov", "avi", "mkv", "webm", "flv", "m4v",
              "jpg", "jpeg", "png", "gif", "webp"],
        accept_multiple_files=True,
        help="Select one or more files, then click Upload.",
    )

    if uploaded_files:
        btn_label = (
            f"Add {len(uploaded_files)} file(s) to session"
            if st.session_state.session_id
            else f"Upload {len(uploaded_files)} file(s)"
        )
        if st.button(btn_label, type="primary", use_container_width=True):
            params = {}
            if st.session_state.session_id:
                params["session_id"] = st.session_state.session_id

            multipart = [
                ("files", (f.name, f.getvalue(), "application/octet-stream"))
                for f in uploaded_files
            ]

            with st.spinner(f"Uploading {len(uploaded_files)} file(s)…"):
                try:
                    resp = requests.post(
                        f"{BACKEND}/upload",
                        files=multipart,
                        params=params,
                        timeout=120,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.session_id = data["session_id"]

                    for item in data["uploaded"]:
                        if item["type"] == "video":
                            # avoid duplicates if re-uploading same session
                            ids = {v["file_id"] for v in st.session_state.videos}
                            if item["file_id"] not in ids:
                                st.session_state.videos.append(item)
                        else:
                            ids = {img["file_id"] for img in st.session_state.images}
                            if item["file_id"] not in ids:
                                st.session_state.images.append(item)

                    st.success(f"Uploaded {len(data['uploaded'])} file(s)")
                    st.rerun()

                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach backend — is `uvicorn main:app --port 8067` running?")
                except requests.HTTPError as e:
                    st.error(f"Upload failed: {backend_error(e)}")

    # ── Loaded media summary ──────────────────────────────────────────────────
    if st.session_state.session_id:
        st.divider()
        st.caption(f"Session `{st.session_state.session_id[:8]}…`")

        if st.session_state.videos:
            st.markdown("**Videos**")
            for i, v in enumerate(st.session_state.videos, 1):
                m = v.get("metadata", {})
                with st.expander(f"video{i}: {v['filename']}"):
                    st.caption(f"`{v['file_id'][:8]}…`  ·  {fmt_bytes(v['size_bytes'])}")
                    c1, c2 = st.columns(2)
                    c1.metric("Duration", m.get("duration", "—"))
                    c1.metric("FPS", m.get("fps", "—"))
                    c2.metric("Resolution", m.get("resolution", "—"))
                    c2.metric("Codec", m.get("codec", "—"))

        if st.session_state.images:
            st.markdown("**Images**")
            for i, img in enumerate(st.session_state.images, 1):
                st.caption(f"image{i}: {img['filename']}  ·  `{img['file_id'][:8]}…`")

        # ── Latest output ─────────────────────────────────────────────────────
        if st.session_state.latest_output_id:
            st.divider()
            st.markdown("**Latest output** *(default input for next edit)*")
            out_id   = st.session_state.latest_output_id
            out_name = st.session_state.latest_output_name
            if out_id in st.session_state.downloads:
                data, _ = st.session_state.downloads[out_id]
                st.download_button(
                    f"⬇ {out_name}",
                    data=data,
                    file_name=out_name,
                    mime="video/mp4",
                    use_container_width=True,
                    key="sidebar_latest",
                )

        # ── All outputs ───────────────────────────────────────────────────────
        if st.session_state.downloads:
            st.divider()
            st.markdown("**All outputs**")
            for i, (out_id, (data, name)) in enumerate(st.session_state.downloads.items()):
                st.download_button(
                    f"⬇ {name}",
                    data=data,
                    file_name=name,
                    mime="video/mp4",
                    use_container_width=True,
                    key=f"sidebar_dl_{i}",
                )

        st.divider()
        if st.button("New session", use_container_width=True):
            reset()
            st.rerun()


# ── Mode switch: Chat editor (existing) vs Auto-Enhance Template (new) ──────────
_mode = st.radio(
    "Mode",
    ["💬 Chat Editor", "✨ Auto-Enhance Template"],
    horizontal=True,
    label_visibility="collapsed",
)
if _mode == "✨ Auto-Enhance Template":
    render_template_tab()
    st.stop()

# ── Main area ─────────────────────────────────────────────────────────────────
if not st.session_state.session_id or not st.session_state.videos:
    st.markdown("## Upload media to get started")
    st.markdown(
        "Use the sidebar to upload one or more videos (and optionally images), "
        "then describe your edit in plain English:\n\n"
        "- *Trim seconds 10–30 from video1*\n"
        "- *Make video1 black and white*\n"
        "- *Speed up video2 by 2×*\n"
        "- *Merge video1 and video2 side by side*\n"
        "- *Overlay image1 in the top-right corner of video1*\n"
        "- *Extract audio from video1 as MP3*"
    )
    st.stop()

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("command"):
            with st.expander("FFmpeg command"):
                st.code(msg["command"], language="bash")
        if msg.get("output_id"):
            out_id = msg["output_id"]
            if out_id in st.session_state.downloads:
                data, name = st.session_state.downloads[out_id]
                st.download_button(
                    f"⬇ {name}",
                    data=data,
                    file_name=name,
                    mime="video/mp4",
                    key=f"chat_dl_{out_id}",
                )

# ── Chat input ────────────────────────────────────────────────────────────────
prompt = st.chat_input("Describe your edit…")

if prompt:
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and processing…"):
            try:
                resp = requests.post(
                    f"{BACKEND}/chat",
                    json={"session_id": st.session_state.session_id, "message": prompt},
                    timeout=360,
                )
                resp.raise_for_status()
                data = resp.json()
                output_id = data["output_id"]
                command = data["command_executed"]

                dl = requests.get(f"{BACKEND}/download/{output_id}", timeout=120)
                dl.raise_for_status()
                out_name = f"output_{output_id[:8]}.mp4"
                st.session_state.downloads[output_id] = (dl.content, out_name)
                st.session_state.latest_output_id   = output_id
                st.session_state.latest_output_name = out_name

                reply = "Done! Download the result below or from the sidebar."
                st.write(reply)
                with st.expander("FFmpeg command"):
                    st.code(command, language="bash")
                st.download_button(
                    f"⬇ {out_name}",
                    data=dl.content,
                    file_name=out_name,
                    mime="video/mp4",
                    key=f"inline_dl_{output_id}",
                )

                st.session_state.chat.append({
                    "role": "assistant",
                    "content": reply,
                    "command": command,
                    "output_id": output_id,
                })

            except requests.exceptions.ConnectionError:
                err = "Cannot reach backend — is `uvicorn main:app --port 8067` running?"
                st.error(err)
                st.session_state.chat.append({"role": "assistant", "content": err})

            except requests.HTTPError as e:
                err = f"Error: {backend_error(e)}"
                st.error(err)
                st.session_state.chat.append({"role": "assistant", "content": err})

    st.rerun()
