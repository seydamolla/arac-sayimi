"""Serve the local presentation website and process uploaded videos."""

import argparse
import csv
import json
import os
import subprocess
import uuid
import webbrowser
from pathlib import Path
from threading import Lock, Thread
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import torch
from flask import Flask, abort, jsonify, request, send_from_directory
from imageio_ffmpeg import get_ffmpeg_exe
from ultralytics.utils.downloads import attempt_download_asset
from werkzeug.serving import make_server

REPO = Path(__file__).resolve().parent
SITE = REPO / "web"
RUNS = REPO / "runs/web"
BASE_WEIGHTS = REPO / "models/yolo11n.pt"
SCOOTER_WEIGHTS = REPO / "models/arac-sayimi-ince-ayar.pt"
TRACKER = REPO / "configs/bytetrack-yakin-arac.yaml"
SCOOTER_TRACKER = REPO / "configs/bytetrack-scooter-deneysel.yaml"
MODES = {
    "mixed": (None, "YOLO11n + ince ayarlı e-scooter modeli"),
    "traffic": (None, "YOLO11n · Yakın araç ayarı"),
    "bike": ("bisiklet", "YOLO11n · Bisiklet"),
    "scooter": ("e-scooter", "İnce ayarlı YOLO11n · E-scooter"),
}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
from app import count, video_metadata

web = Flask(__name__, static_folder=None)
web.config.update(
    MAX_CONTENT_LENGTH=126 * 1024 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"]
)
state_lock = Lock()
busy = Lock()
jobs: dict[str, dict[str, Any]] = {}


def update_job(job_id: str, **fields: Any) -> None:
    """Publish one coherent job state for browser polling."""
    with state_lock:
        jobs[job_id].update(fields)


def process_video(
    job_id: str, video: Path, mode: str, line: list[float] | None,
    resolution: int, automatic_line: bool,
) -> None:
    """Run the selected detector profile and generate browser-ready output."""
    folder = video.parent
    result = folder / "sayim.mp4"
    web_video = folder / "sonuc.mp4"
    try:
        update_job(job_id, status="Video okunuyor…")
        capture = cv2.VideoCapture(str(video))
        try:
            if not capture.isOpened():
                raise ValueError("Video okunamadı. Başka bir video dosyası seç.")
            width, height, fps = video_metadata(capture)
            length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if length < 1 or length / fps > 240 or max(width, height) > 4096:
                raise ValueError(
                    "En fazla 4 dakikalık, 4096 piksel genişliğe kadar bir video kullan."
                )
        finally:
            capture.release()
        if automatic_line:
            if height > width or mode in {"bike", "scooter"}:
                line = [0.50, 0.06, 0.50, 0.90]
            else:
                line = [0.08, 0.58, 0.92, 0.58]
        update_job(job_id, status=f"Model hazırlanıyor · 0 / {length} kare", frame=0, total_frames=length)
        only, model_name = MODES[mode]
        scooter_only = mode == "scooter"
        count(
            argparse.Namespace(
                video=video,
                output=result,
                line=line,
                margin=6,
                imgsz=resolution,
                device=None,
                only=only,
                weights=str(SCOOTER_WEIGHTS if scooter_only else BASE_WEIGHTS),
                scooter_weights=str(SCOOTER_WEIGHTS) if mode == "mixed" else None,
                tracker=str(SCOOTER_TRACKER if scooter_only else TRACKER),
                conf=0.025 if scooter_only else 0.05,
                render_limit=1920,
                on_progress=lambda frame: update_job(
                    job_id, status=f"{frame} / {length} kare işlendi", frame=frame
                ),
            )
        )
        update_job(job_id, status="Sayım bitti, sonuç videosu hazırlanıyor…", frame=length)
        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(result),
                "-an",
                "-vf",
                "scale='min(1920,iw)':-2",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(web_video),
            ],
            check=True,
            timeout=240,
        )
        result.unlink()
        summary = json.loads(result.with_suffix(".json").read_text(encoding="utf-8"))
        with result.with_suffix(".csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            events = [
                {
                    "second": float(row["saniye"]),
                    "category": row["sinif"],
                    "id": row["takip_id"],
                }
                for row in csv.DictReader(stream)
            ]
        url = f"api/jobs/{job_id}/"
        update_job(
            job_id,
            state="complete",
            status="Sayım tamamlandı.",
            scene={
                "tab": "Son analiz",
                "title": "Yüklenen video",
                "kind": "YEREL ANALİZ",
                "model": model_name,
                "video": url + "sonuc.mp4",
                "csv": url + "sayim.csv",
                "actual": summary["toplam"],
                "expected": None,
                "counts": summary["siniflar"],
                "events": events,
                "visible": line is None,
                "line": line,
                "automaticLine": automatic_line,
                "experimental": mode == "mixed",
                "note": (
                    "Karma sayım deneysel. Sonucu elle kontrol et."
                    if mode == "mixed"
                    else "Bu video için elle sayım girilmedi."
                ),
            },
        )
    except ValueError as error:
        update_job(job_id, state="error", error=str(error))
    except Exception:
        web.logger.exception("Video processing failed for job %s", job_id)
        update_job(
            job_id,
            state="error",
            error="Video işlenemedi. Başka bir video deneyebilirsin.",
        )
    finally:
        video.unlink(missing_ok=True)
        busy.release()


@web.get("/")
def index() -> Any:
    return send_from_directory(SITE, "index.html")


@web.get("/<path:name>")
def assets(name: str) -> Any:
    return send_from_directory(SITE, name)


@web.get("/api/health")
def health() -> Any:
    response = jsonify(
        ready=all(
            path.is_file()
            for path in (BASE_WEIGHTS, SCOOTER_WEIGHTS, TRACKER, SCOOTER_TRACKER)
        )
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@web.errorhandler(413)
def too_large(_error: Any) -> Any:
    return jsonify(error="Video 125 MB sınırını aşıyor."), 413


@web.post("/api/jobs")
def submit() -> Any:
    origin = request.headers.get("Origin")
    if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
        abort(403)
    uploaded = request.files.get("video")
    suffix = (
        Path(uploaded.filename or "").suffix.lower() if uploaded is not None else ""
    )
    mode = request.form.get("mode")
    method = request.form.get("method", "line")
    line_placement = request.form.get("line_placement", "manual")
    automatic_line = method == "line" and line_placement == "auto"
    orientation = request.form.get("orientation")
    position = request.form.get("position", type=int)
    resolution = request.form.get("resolution", 640, type=int)
    if (
        uploaded is None
        or suffix not in VIDEO_TYPES
        or mode not in MODES
        or method not in {"line", "visible"}
        or line_placement not in {"auto", "manual"}
        or (method == "line" and not automatic_line and (
            orientation not in {"horizontal", "vertical"}
            or position is None
            or not 10 <= position <= 90
        ))
        or resolution not in {640, 960, 1280}
    ):
        return jsonify(error="Geçerli bir video, sayım modu ve çizgi konumu seç."), 400
    if not busy.acquire(blocking=False):
        return (
            jsonify(error="Bir video işleniyor. Sayım tamamlanınca tekrar dene."),
            409,
        )
    job_id = uuid.uuid4().hex
    folder = RUNS / job_id
    try:
        folder.mkdir(parents=True)
        video = folder / ("girdi" + suffix)
        uploaded.save(video)
        if not 0 < video.stat().st_size <= 125 * 1024 * 1024:
            video.unlink(missing_ok=True)
            busy.release()
            return jsonify(error="Boş olmayan ve 125 MB’ı aşmayan bir video seç."), 400
        line = None
        if method == "line" and not automatic_line and position is not None:
            value = position / 100
            line = (
                [0.08, value, 0.92, value]
                if orientation == "horizontal"
                else [value, 0.06, value, 0.90]
            )
        with state_lock:
            jobs[job_id] = {"state": "running", "status": "Video sıraya alındı…"}
        Thread(
            target=process_video,
            args=(job_id, video, mode, line, resolution, automatic_line),
            daemon=True,
        ).start()
    except Exception:
        busy.release()
        raise
    return jsonify(id=job_id), 202


@web.get("/api/jobs/<job_id>")
def report(job_id: str) -> Any:
    with state_lock:
        if job_id not in jobs:
            abort(404)
        return jsonify(jobs[job_id])


@web.get("/api/jobs/<job_id>/<name>")
def result_asset(job_id: str, name: str) -> Any:
    with state_lock:
        if jobs.get(job_id, {}).get("state") != "complete" or name not in {
            "sonuc.mp4",
            "sayim.csv",
        }:
            abort(404)
    return send_from_directory(RUNS / job_id, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    cv2.setNumThreads(2)
    url = f"http://127.0.0.1:{args.port}/"
    if args.open:
        try:
            with urlopen(url + "api/health", timeout=0.5) as response:
                if json.load(response).get("ready"):
                    webbrowser.open(url)
                    return
        except (URLError, TimeoutError, ValueError):
            pass
    if not BASE_WEIGHTS.is_file():
        print("İlk kurulum için YOLO11n ağırlıkları indiriliyor…", flush=True)
        try:
            attempt_download_asset(BASE_WEIGHTS)
        except OSError as error:
            parser.exit(1, f"YOLO11n indirilemedi. README’deki indirme bağlantısını kullan.\n{error}\n")
        if not BASE_WEIGHTS.is_file():
            parser.exit(1, "YOLO11n dosyası bulunamadı. README’deki indirme bağlantısını kullan.\n")
    server = make_server("127.0.0.1", args.port, web, threaded=True)
    print(f"Araç Sayımı açıldı. Tarayıcı adresi: {url}", flush=True)
    if args.open:
        Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
