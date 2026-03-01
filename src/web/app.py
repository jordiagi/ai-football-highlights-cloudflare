import json
import math
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"
OUTPUT_ROOT = BASE_DIR / "output"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STAGING_DIR = BASE_DIR / "output" / "_staging"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from download import download_youtube

app = FastAPI(title="Football Highlights AI Web")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

jobs_lock = threading.Lock()
jobs: Dict[str, Dict[str, Any]] = {}

# Staging image registry: image_id -> {path, filename, role}
staging_lock = threading.Lock()
staging: Dict[str, Dict[str, Any]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _job_file(job_id: str) -> Path:
    return OUTPUT_ROOT / job_id / "job.json"


def _safe_job_snapshot(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "progress": job["progress"],
        "current_step": job["current_step"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "output_dir": job["output_dir"],
        "config_path": job["config_path"],
        "input_dir": job["input_dir"],
        "video_path": job.get("video_path"),
        "youtube_url": job.get("youtube_url"),
        "expected_chunks": job.get("expected_chunks"),
        "pid": job.get("pid"),
        "returncode": job.get("returncode"),
        "logs": job.get("logs", []),
    }


def _persist_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        snapshot = _safe_job_snapshot(job)

    jf = _job_file(job_id)
    jf.parent.mkdir(parents=True, exist_ok=True)
    with jf.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)


def _append_log(job_id: str, line: str) -> None:
    clean = line.rstrip("\n")
    if not clean:
        return

    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        logs = job.setdefault("logs", [])
        logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {clean}")
        if len(logs) > 500:
            job["logs"] = logs[-500:]
        job["updated_at"] = _now_iso()

    _persist_job(job_id)


def _update_job(job_id: str, **kwargs: Any) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        for key, value in kwargs.items():
            job[key] = value
        job["updated_at"] = _now_iso()

    _persist_job(job_id)


def _compute_expected_chunks(video_path: str, chunk_seconds: int) -> Optional[int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if total_frames <= 0:
        return None
    chunk_frames = max(1, int(max(120, min(300, int(chunk_seconds))) * fps))
    return int(math.ceil(total_frames / chunk_frames))


def _infer_step_progress(job: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = Path(job["output_dir"])
    progress = max(1, int(job.get("progress", 1)))
    step = job.get("current_step", "Initializing")

    checkpoints = sorted((out_dir / "checkpoints").glob("chunk_*.json"))
    expected_chunks = job.get("expected_chunks")
    if checkpoints:
        if expected_chunks and expected_chunks > 0:
            ratio = min(1.0, len(checkpoints) / expected_chunks)
            progress = max(progress, int(5 + 35 * ratio))
            step = f"Detecting players ({len(checkpoints)}/{expected_chunks} chunks)"
        else:
            progress = max(progress, min(35, 5 + len(checkpoints)))
            step = f"Detecting players ({len(checkpoints)} chunks)"

    if (out_dir / "detections.json").exists():
        progress = max(progress, 50)
        step = "Matching target player"
    if (out_dir / "target_match.json").exists():
        progress = max(progress, 65)
        step = "Building segments"
    if (out_dir / "segments.json").exists():
        progress = max(progress, 75)
        step = "Ranking segments"
    if (out_dir / "ranked_segments.json").exists():
        progress = max(progress, 85)
        step = "Exporting highlights"
    if (out_dir / "highlight_all.mp4").exists():
        progress = max(progress, 92)
        step = "Exporting short reel"
    if (out_dir / "highlight_short.mp4").exists():
        progress = max(progress, 97)
        step = "Finalizing"

    return {"progress": min(progress, 99), "current_step": step}


def _job_monitor(job_id: str, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        with jobs_lock:
            job = jobs.get(job_id)
            if not job or job.get("status") != "running":
                return
            inferred = _infer_step_progress(job)
            changed = (
                inferred["progress"] != job.get("progress")
                or inferred["current_step"] != job.get("current_step")
            )
            if changed:
                job["progress"] = inferred["progress"]
                job["current_step"] = inferred["current_step"]
                job["updated_at"] = _now_iso()
        if changed:
            _persist_job(job_id)
        stop_event.wait(1.0)


def _run_pipeline_subprocess(job_id: str) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        config_path = job["config_path"]
        youtube_url = job.get("youtube_url")
        video_path = job.get("video_path")

    if youtube_url:
        _update_job(job_id, status="running", progress=1, current_step="Downloading YouTube video")

        last_pct = {"value": -1}

        def _log_download_progress(message: str) -> None:
            if message.startswith("Downloading... ") and message.endswith("%"):
                try:
                    pct = int(message.split("Downloading... ", 1)[1].removesuffix("%"))
                except ValueError:
                    _append_log(job_id, message)
                    return
                if pct == last_pct["value"]:
                    return
                last_pct["value"] = pct
            _append_log(job_id, message)

        try:
            final_video_path = download_youtube(
                youtube_url,
                str(video_path),
                progress_callback=_log_download_progress,
            )
            try:
                cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
                chunk_seconds = int(cfg.get("processing", {}).get("chunk_seconds", 180))
            except Exception:
                chunk_seconds = 180
            expected_chunks = _compute_expected_chunks(
                video_path=str(final_video_path),
                chunk_seconds=chunk_seconds,
            )
            _update_job(
                job_id,
                current_step="YouTube download complete",
                progress=5,
                expected_chunks=expected_chunks,
            )
        except Exception as exc:
            _append_log(job_id, f"YouTube download failed: {exc}")
            _update_job(
                job_id,
                status="failed",
                current_step="YouTube download failed",
                progress=100,
                returncode=-1,
                pid=None,
            )
            return

    cmd = [sys.executable, str(BASE_DIR / "src" / "pipeline.py"), "--config", config_path]
    _update_job(job_id, status="running", progress=1, current_step="Starting pipeline")

    stop_event = threading.Event()
    monitor_thread = threading.Thread(target=_job_monitor, args=(job_id, stop_event), daemon=True)
    monitor_thread.start()

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        _update_job(job_id, pid=proc.pid)

        if proc.stdout is not None:
            for line in proc.stdout:
                _append_log(job_id, line)

        returncode = proc.wait()
    except Exception as exc:
        stop_event.set()
        monitor_thread.join(timeout=2)
        _append_log(job_id, f"Failed to run subprocess: {exc}")
        _update_job(
            job_id,
            status="failed",
            current_step="Failed to start subprocess",
            progress=100,
            returncode=-1,
        )
        return

    stop_event.set()
    monitor_thread.join(timeout=2)

    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return

    summary_path = Path(job["output_dir"]) / "summary.json"
    if returncode == 0 and summary_path.exists():
        _append_log(job_id, "Pipeline finished successfully.")
        _update_job(
            job_id,
            status="done",
            current_step="Completed",
            progress=100,
            returncode=returncode,
            pid=None,
        )
    else:
        _append_log(job_id, f"Pipeline failed with exit code {returncode}.")
        _update_job(
            job_id,
            status="failed",
            current_step="Pipeline failed",
            progress=100,
            returncode=returncode,
            pid=None,
        )


def _deep_merge(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _save_upload(upload: UploadFile, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        shutil.copyfileobj(upload.file, f)


def _load_existing_jobs() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for jf in OUTPUT_ROOT.glob("*/job.json"):
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
            job_id = payload.get("job_id")
            if not job_id:
                continue
            payload.setdefault("logs", [])
            with jobs_lock:
                jobs[job_id] = payload
        except Exception:
            continue


@app.on_event("startup")
def _startup() -> None:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    _load_existing_jobs()


@app.get("/")
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# ---------------------------------------------------------------------------
# Image staging endpoints
# ---------------------------------------------------------------------------

@app.post("/api/images/upload")
async def upload_images(
    images: List[UploadFile] = File(...),
) -> List[Dict[str, Any]]:
    """Upload one or more player images for staging. Returns image metadata + preview URL."""
    results = []
    for img in images:
        fname = img.filename or "image"
        suffix = Path(fname).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise HTTPException(status_code=400, detail=f"Unsupported image format: {fname}. Use .jpg/.jpeg/.png/.webp")

        image_id = uuid.uuid4().hex[:12]
        dst = STAGING_DIR / f"{image_id}{suffix}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as f:
            shutil.copyfileobj(img.file, f)

        entry = {
            "image_id": image_id,
            "filename": fname,
            "path": str(dst),
            "role": "gallery",  # default; UI will let user change to "current_game"
        }
        with staging_lock:
            staging[image_id] = entry

        results.append({
            "image_id": image_id,
            "filename": fname,
            "url": f"/api/images/{image_id}",
            "role": "gallery",
        })
    return results


@app.get("/api/images/{image_id}")
def serve_image(image_id: str) -> FileResponse:
    """Serve a staged image for preview."""
    # Sanitize
    if not image_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid image id")

    with staging_lock:
        entry = staging.get(image_id)

    if not entry:
        # Try to find it on disk
        matches = list(STAGING_DIR.glob(f"{image_id}.*"))
        if not matches:
            raise HTTPException(status_code=404, detail="Image not found")
        path = matches[0]
    else:
        path = Path(entry["path"])

    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file missing")

    suffix = path.suffix.lower()
    media_type = "image/png" if suffix == ".png" else "image/jpeg"
    return FileResponse(path=path, media_type=media_type)


# ---------------------------------------------------------------------------
# Job endpoints
# ---------------------------------------------------------------------------

@app.post("/api/run")
async def run_job(
    video: Optional[UploadFile] = File(None),
    youtube_url: Optional[str] = Form(None),
    player_name: str = Form(...),
    # New multi-image fields: JSON arrays of image_ids and their roles
    image_ids: Optional[str] = Form(None),   # JSON array of image_id strings
    image_roles: Optional[str] = Form(None),  # JSON array of "current_game"|"gallery"
    # Legacy single reference image (kept for backward compat)
    reference_image: Optional[UploadFile] = File(None),
    gallery_path: Optional[str] = Form(None),
    config_json: Optional[str] = Form(None),
) -> Dict[str, Any]:
    youtube_url = youtube_url.strip() if youtube_url else None
    if video and not video.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Video must be .mp4")
    if not video and not youtube_url:
        raise HTTPException(status_code=400, detail="Provide either a .mp4 video upload or a YouTube URL")

    # Resolve images from staged uploads or legacy single upload
    current_game_paths: List[str] = []
    gallery_upload_paths: List[str] = []

    if image_ids:
        try:
            ids = json.loads(image_ids)
            roles = json.loads(image_roles) if image_roles else []
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image_ids/image_roles JSON: {exc}") from exc

        if len(roles) != len(ids):
            raise HTTPException(status_code=400, detail="image_ids and image_roles must have the same length")

        with staging_lock:
            for img_id, role in zip(ids, roles):
                entry = staging.get(img_id)
                if not entry:
                    raise HTTPException(status_code=400, detail=f"Unknown image_id: {img_id}")
                if role == "current_game":
                    current_game_paths.append(entry["path"])
                else:
                    gallery_upload_paths.append(entry["path"])

    # Fallback: legacy single reference_image upload
    if not current_game_paths and reference_image:
        suffix = Path(reference_image.filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            raise HTTPException(status_code=400, detail="Reference image must be .jpg/.jpeg/.png")
        # Will be saved into job input dir below

    if not current_game_paths and not reference_image:
        raise HTTPException(status_code=400, detail="Provide at least one current-game reference image")

    job_id = uuid.uuid4().hex[:12]
    job_dir = OUTPUT_ROOT / job_id
    input_dir = job_dir / "input"
    refs_dir = input_dir / "refs"
    job_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    video_dst = input_dir / "video.mp4"

    if video:
        _save_upload(video, video_dst)

    # Copy staged current-game images into job input dir
    final_current_game_paths: List[str] = []
    if current_game_paths:
        for i, src in enumerate(current_game_paths):
            suffix = Path(src).suffix
            dst = refs_dir / f"current_{i}{suffix}"
            shutil.copy2(src, dst)
            final_current_game_paths.append(str(dst))
    elif reference_image:
        ref_suffix = Path(reference_image.filename).suffix.lower() or ".jpg"
        ref_dst = refs_dir / f"reference{ref_suffix}"
        _save_upload(reference_image, ref_dst)
        final_current_game_paths.append(str(ref_dst))

    # Copy staged gallery images into refs dir (named gallery_N.ext)
    final_gallery_dir: Optional[str] = gallery_path.strip() if gallery_path and gallery_path.strip() else None
    if gallery_upload_paths:
        gallery_upload_dir = refs_dir / "gallery"
        gallery_upload_dir.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(gallery_upload_paths):
            suffix = Path(src).suffix
            shutil.copy2(src, gallery_upload_dir / f"gallery_{i}{suffix}")
        if not final_gallery_dir:
            final_gallery_dir = str(gallery_upload_dir)

    # Pick a primary ref for legacy config field
    primary_ref = final_current_game_paths[0] if final_current_game_paths else ""

    default_cfg: Dict[str, Any] = {
        "video_path": str(video_dst),
        "target": {
            "name": player_name,
            "jersey_number": None,
            "ref_current_game": primary_ref,
            "ref_current_game_list": final_current_game_paths,
            "ref_gallery": final_gallery_dir,
        },
        "processing": {
            "detect_stride": 6,
            "min_target_conf": 0.75,
            "reid_refresh_seconds": 2.0,
            "max_lost_seconds": 5.0,
        },
        "clips": {
            "pre_seconds": 3,
            "post_seconds": 3,
            "min_clip_seconds": 3,
            "merge_gap_seconds": 1.0,
        },
        "short_reel": {
            "mode": "motion+audio",
            "target_minutes": 3.0,
            "top_k_segments": 12,
        },
        "output_dir": str(job_dir),
    }

    if config_json:
        try:
            parsed = json.loads(config_json)
            if not isinstance(parsed, dict):
                raise ValueError("config_json must be a JSON object")
            default_cfg = _deep_merge(default_cfg, parsed)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid config_json: {exc}") from exc

    # Ensure overrides aren't lost after merge
    default_cfg["video_path"] = str(video_dst)
    default_cfg.setdefault("target", {})
    default_cfg["target"]["name"] = player_name
    default_cfg["target"]["ref_current_game"] = primary_ref
    default_cfg["target"]["ref_current_game_list"] = final_current_game_paths
    default_cfg["target"]["ref_gallery"] = final_gallery_dir or default_cfg["target"].get("ref_gallery")
    default_cfg["output_dir"] = str(job_dir)

    config_path = job_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(default_cfg, f, indent=2)

    expected_chunks = _compute_expected_chunks(
        video_path=str(video_dst),
        chunk_seconds=int(default_cfg.get("processing", {}).get("chunk_seconds", 180)),
    ) if video else None

    job_record = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "current_step": "Queued",
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "output_dir": str(job_dir),
        "config_path": str(config_path),
        "input_dir": str(input_dir),
        "video_path": str(video_dst),
        "youtube_url": youtube_url,
        "expected_chunks": expected_chunks,
        "pid": None,
        "returncode": None,
        "logs": [
            f"[{datetime.now().strftime('%H:%M:%S')}] Job created.",
            f"[{datetime.now().strftime('%H:%M:%S')}] Input source: {'YouTube URL' if youtube_url else 'Uploaded video'}.",
            f"[{datetime.now().strftime('%H:%M:%S')}] Reference images: {len(final_current_game_paths)} current-game, {len(gallery_upload_paths)} gallery.",
        ],
    }

    with jobs_lock:
        jobs[job_id] = job_record

    _persist_job(job_id)

    worker = threading.Thread(target=_run_pipeline_subprocess, args=(job_id,), daemon=True)
    worker.start()

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def get_status(job_id: str) -> Dict[str, Any]:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        payload = _safe_job_snapshot(job)

    payload["log_tail"] = "\n".join(payload.get("logs", [])[-200:])
    return payload


@app.get("/api/jobs")
def list_jobs(limit: int = 20) -> List[Dict[str, Any]]:
    with jobs_lock:
        items = sorted(jobs.values(), key=lambda j: j.get("created_at", ""), reverse=True)[: max(1, min(limit, 100))]
        return [
            {
                "job_id": j["job_id"],
                "status": j["status"],
                "progress": j["progress"],
                "current_step": j["current_step"],
                "created_at": j["created_at"],
                "updated_at": j["updated_at"],
            }
            for j in items
        ]


@app.get("/api/download/{job_id}/{file_name}")
def download_file(job_id: str, file_name: str) -> FileResponse:
    allowed = {"highlight_all.mp4", "highlight_short.mp4"}
    if file_name not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported file")

    file_path = OUTPUT_ROOT / job_id / file_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path=file_path, filename=file_name, media_type="video/mp4")


@app.get("/api/segments/{job_id}")
def get_segments(job_id: str) -> Dict[str, Any]:
    segments_path = OUTPUT_ROOT / job_id / "segments.json"
    if not segments_path.exists():
        raise HTTPException(status_code=404, detail="segments.json not found")

    try:
        payload = json.loads(segments_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load segments: {exc}") from exc

    segments = payload.get("segments", [])
    normalized = []
    for seg in segments:
        row = dict(seg)
        row.setdefault("avg_confidence", None)
        normalized.append(row)

    return {
        **payload,
        "segments": normalized,
    }
