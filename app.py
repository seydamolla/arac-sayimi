"""Train a YOLO11 detector and count vehicle crossings in an MP4."""

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from typing import Any

import cv2
from ultralytics.models import YOLO

from line_count import LineCounter

ROOT = Path(__file__).resolve().parent
CATEGORIES = {
    "car": "otomobil",
    "suv": "otomobil",
    "bicycle": "bisiklet",
    "cyclist": "bisiklet",
    "motorcycle": "motosiklet",
    "e_scooter": "e-scooter",
    "e-scooter": "e-scooter",
    "bus": "otobüs",
    "truck": "kamyon",
    "delivery_van": "kamyonet",
}


def train(args: argparse.Namespace) -> None:
    """Fit the detector from pretrained weights using a local YOLO YAML."""
    if not args.data.is_file():
        raise ValueError(
            f"Veri seti bulunamadı: {args.data}. Önce prepare_data.py çalıştır."
        )
    model = YOLO(args.weights)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs"),
        name="egitim",
        seed=42,
    )


def video_metadata(capture: Any) -> tuple[int, int, float]:
    """Return validated source dimensions and frame rate."""
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if width < 1 or height < 1 or not isfinite(fps) or fps <= 0:
        raise ValueError("Video boyutu veya kare hızı okunamadı.")
    return width, height, fps


def tracked_rows(result: Any) -> list[tuple[int, int, list[float], float]]:
    """Read IDs, classes and corners from a tracked frame."""
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    values = boxes.cpu().numpy()
    return [
        (int(track), int(category), corners, float(confidence))
        for track, category, corners, confidence in zip(
            values.id.tolist(), values.cls.tolist(), values.xyxy.tolist(),
            values.conf.tolist(), strict=True
        )
    ]


def overlaps_vehicle(vehicle: list[float], scooter: list[float]) -> bool:
    """Check if the smaller vehicle box substantially overlaps the scooter."""
    x1, y1, x2, y2 = vehicle
    a, b, c, d = scooter
    overlap = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
    smaller = min((x2 - x1) * (y2 - y1), (c - a) * (d - b))
    return smaller > 0 and overlap / smaller >= 0.60


def confirmed_scooter_indices(
    rows: list[tuple[int, int, list[float], float]],
    evidence: dict[int, list[int]],
    frame: int,
) -> list[int]:
    """Require repeated confident detections before overriding primary classes."""
    for track in list(evidence):
        recent = [seen for seen in evidence[track] if frame - seen <= 6]
        if recent:
            evidence[track] = recent
        else:
            del evidence[track]
    confirmed = []
    for index, (track, _, _, confidence) in enumerate(rows):
        if confidence >= 0.18:
            evidence.setdefault(track, []).append(frame)
        if confidence >= 0.12 and len(evidence.get(track, [])) >= 3:
            confirmed.append(index)
    return confirmed


def count(args: argparse.Namespace) -> None:
    """Write an annotated video, event CSV and per-class JSON totals."""
    if not args.video.is_file():
        raise ValueError(f"Video bulunamadı: {args.video}")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Çıktı dosyasının uzantısı .mp4 olmalı.")
    if args.line is not None and not all(0 <= coordinate <= 1 for coordinate in args.line):
        raise ValueError("Çizgi koordinatları 0 ile 1 arasında olmalı.")

    video_path = args.output
    csv_path = video_path.with_suffix(".csv")
    json_path = video_path.with_suffix(".json")
    for path in (video_path, csv_path, json_path):
        if path.exists():
            raise ValueError(f"Çıktı zaten var: {path}. Başka bir çıktı adı seç.")
    video_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    names = {
        key: name
        for key, value in model.names.items()
        if (name := CATEGORIES.get(value.lower())) is not None
        and (args.only is None or name == args.only)
    }
    ids = list(names)
    if not ids:
        raise ValueError("Modelde desteklenen araç sınıfı bulunamadı.")
    scooter_weights = getattr(args, "scooter_weights", None)
    scooter_model = YOLO(scooter_weights) if scooter_weights else None
    scooter_ids = (
        [
            key
            for key, name in scooter_model.names.items()
            if CATEGORIES.get(name) == "e-scooter"
        ]
        if scooter_model is not None
        else []
    )
    if scooter_model is not None and not scooter_ids:
        raise ValueError("Scooter modelinde e-scooter sınıfı bulunamadı.")
    scooter_evidence: dict[int, list[int]] = {}

    capture = cv2.VideoCapture(str(args.video))
    output = None
    totals: Counter[str] = Counter()
    visible_votes: dict[int, Counter[str]] = {}
    visible_counted: set[int] = set()
    frame_number = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Video açılamadı: {args.video}")
        width, height, fps = video_metadata(capture)
        render_limit = getattr(args, "render_limit", None)
        render_scale = min(1.0, render_limit / max(width, height)) if render_limit else 1.0
        if render_scale < 1:
            width = max(2, round(width * render_scale / 2) * 2)
            height = max(2, round(height * render_scale / 2) * 2)
        counter = None
        if args.line is not None:
            x1, y1, x2, y2 = args.line
            start = (round(x1 * (width - 1)), round(y1 * (height - 1)))
            end = (round(x2 * (width - 1)), round(y2 * (height - 1)))
            counter = LineCounter(start, end, args.margin * render_scale, max(1, round(fps)))
        min_observations = max(3, round(fps * 0.20))
        callback = getattr(args, "on_progress", None)
        output = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height)
        )
        if not output.isOpened():
            raise ValueError(f"MP4 yazıcı açılamadı: {video_path}")

        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("kare", "saniye", "takip_id", "sinif", "yon"))
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_number += 1
                if render_scale < 1:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                scooter_result = None
                scooters: list[tuple[int, int, list[float], float]] = []
                if scooter_model is not None:
                    scooter_result = scooter_model.track(
                        frame,
                        persist=True,
                        tracker=str(ROOT / "configs/bytetrack-scooter-deneysel.yaml"),
                        classes=scooter_ids,
                        conf=0.025,
                        imgsz=args.imgsz,
                        device=args.device,
                        verbose=False,
                    )[0]
                    candidates = tracked_rows(scooter_result)
                    confirmed = confirmed_scooter_indices(candidates, scooter_evidence, frame_number)
                    scooters = [candidates[i] for i in confirmed]
                    scooter_result = scooter_result[confirmed] if confirmed else scooter_result[:0]
                result = model.track(
                    frame,
                    persist=True,
                    tracker=args.tracker,
                    classes=ids,
                    conf=args.conf,
                    imgsz=args.imgsz,
                    device=args.device,
                    verbose=False,
                )[0]
                primary_tracks = tracked_rows(result)
                if counter is None and primary_tracks:
                    # A weak car detection clipped by a side of the frame is
                    # insufficient evidence to count a vehicle.
                    kept = [
                        i
                        for i, (_, cls, (left, _, right, _), confidence)
                        in enumerate(primary_tracks)
                        if names[cls] != "otomobil"
                        or confidence >= 0.35
                        or (left > width * 0.01 and right < width * 0.99)
                    ]
                    if len(kept) != len(primary_tracks):
                        result = result[kept] if kept else result[:0]
                        primary_tracks = [primary_tracks[i] for i in kept]
                if counter is None and not primary_tracks:
                    result = result[:0]
                if scooter_model is not None:
                    kept = [
                        i
                        for i, (_, cls, coords, _) in enumerate(primary_tracks)
                        if names[cls] not in {"bisiklet", "motosiklet"}
                        or not any(overlaps_vehicle(coords, s[2]) for s in scooters)
                    ]
                    if not kept:
                        result = result[:0]
                        primary_tracks = []
                    elif len(kept) < len(primary_tracks):
                        result = result[kept]
                        primary_tracks = [primary_tracks[i] for i in kept]
                observations = [
                    (key if scooter_model is None else key * 2, names[cls], coords, confidence)
                    for key, cls, coords, confidence in primary_tracks
                ]
                observations.extend(
                    (key * 2 + 1, "e-scooter", coords, confidence)
                    for key, _, coords, confidence in scooters
                )
                for track_id, category, (left, _, right, bottom), confidence in observations:
                    if counter is None:
                        if track_id in visible_counted:
                            continue
                        # Weak scooter boxes can extend a track without confirming a new scooter.
                        if category == "e-scooter" and confidence < 0.12:
                            continue
                        votes = visible_votes.setdefault(track_id, Counter())
                        votes[category] += 1
                        if votes[category] < min_observations:
                            continue
                        visible_counted.add(track_id)
                        del visible_votes[track_id]
                        direction = ""
                    else:
                        event = counter.observe(
                            track_id, category, ((left + right) / 2, bottom), frame_number
                        )
                        if event is None:
                            continue
                        category, direction = event.category, event.direction
                    totals[category] += 1
                    writer.writerow(
                        (
                            frame_number,
                            f"{(frame_number - 1) / fps:.3f}",
                            track_id if scooter_model is None else track_id // 2,
                            category,
                            direction,
                        )
                    )
                annotated = result.plot()
                if scooter_result is not None:
                    annotated = scooter_result.plot(img=annotated)
                if counter is not None:
                    counter.prune(frame_number)
                    cv2.line(annotated, counter.start, counter.end, (0, 255, 255), 3)
                cv2.putText(
                    annotated,
                    f"Toplam: {totals.total()}",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                output.write(annotated)
                if callback is not None and (frame_number == 1 or frame_number % 12 == 0):
                    callback(frame_number)
                if frame_number % 150 == 0:
                    print(f"{frame_number} kare işlendi", flush=True)
    except (Exception, KeyboardInterrupt):
        if output is not None:
            output.release()
            output = None
        for path in (video_path, csv_path):
            path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        if output is not None:
            output.release()
    if frame_number == 0:
        video_path.unlink(missing_ok=True)
        csv_path.unlink(missing_ok=True)
        raise ValueError("Video içinde okunabilen kare yok.")
    categories = set(names.values())
    if scooter_model is not None:
        categories.add("e-scooter")
    summary = {
        "kare_sayisi": frame_number,
        "toplam": totals.total(),
        "siniflar": {name: totals[name] for name in sorted(categories)},
        "agirlik": args.weights,
        "cizgi": args.line,
    }
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    unit = "geçiş" if args.line is not None else "takip edilen araç"
    print(f"{totals.total()} {unit} | {video_path} | {csv_path} | {json_path}")


def main() -> None:
    """Parse and run the requested training or counting command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="YOLO veri setiyle model eğit.")
    training.add_argument("--data", type=Path, default=ROOT / "data/training/data.yaml")
    training.add_argument("--weights", default="yolo11n.pt")
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch", type=int, default=8)
    training.add_argument("--workers", type=int, default=0)
    counting = commands.add_parser("count", help="Videoda çizgi geçişlerini say.")
    counting.add_argument("--video", required=True, type=Path)
    counting.add_argument("--output", type=Path, default=ROOT / "runs/sayim.mp4")
    counting.add_argument("--weights", required=True)
    method = counting.add_mutually_exclusive_group(required=True)
    method.add_argument("--line", type=float, nargs=4)
    method.add_argument("--count-visible", action="store_true", help="Çizgisiz araç sayımı yap.")
    counting.add_argument("--margin", type=float, default=6)
    counting.add_argument("--conf", type=float, default=0.15)
    counting.add_argument(
        "--tracker", default="bytetrack.yaml", help="Takipçi YAML dosyası"
    )
    counting.add_argument(
        "--only", choices=sorted(set(CATEGORIES.values())), help="Yalnız bu sınıfı say."
    )
    for command in (training, counting):
        command.add_argument("--imgsz", type=int, default=640)
        command.add_argument("--device", default=None, help="cpu veya CUDA için 0")
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args)
        else:
            count(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Hata: {error}\n")


if __name__ == "__main__":
    main()
