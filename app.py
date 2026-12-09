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


def count(args: argparse.Namespace) -> None:
    """Write an annotated video, event CSV and per-class JSON totals."""
    if not args.video.is_file():
        raise ValueError(f"Video bulunamadı: {args.video}")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("Çıktı dosyasının uzantısı .mp4 olmalı.")
    x1, y1, x2, y2 = args.line
    if not all(0 <= coordinate <= 1 for coordinate in args.line):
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

    capture = cv2.VideoCapture(str(args.video))
    output = None
    totals: Counter[str] = Counter()
    frame_number = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Video açılamadı: {args.video}")
        width, height, fps = video_metadata(capture)
        start = (round(x1 * (width - 1)), round(y1 * (height - 1)))
        end = (round(x2 * (width - 1)), round(y2 * (height - 1)))
        counter = LineCounter(start, end, args.margin, max(1, round(fps)))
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
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    boxes = boxes.cpu().numpy()  # type: ignore[no-untyped-call]
                    track_ids = boxes.id
                    assert track_ids is not None
                    rows = zip(
                        track_ids.tolist(),
                        boxes.cls.tolist(),
                        boxes.xyxy.tolist(),
                        strict=True,
                    )
                    for track_id, class_id, (left, _, right, bottom) in rows:
                        category = names[int(class_id)]
                        center = ((left + right) / 2, bottom)
                        event = counter.observe(
                            int(track_id), category, center, frame_number
                        )
                        if event is not None:
                            totals[event.category] += 1
                            writer.writerow(
                                (
                                    frame_number,
                                    f"{(frame_number - 1) / fps:.3f}",
                                    event.track_id,
                                    event.category,
                                    event.direction,
                                )
                            )
                counter.prune(frame_number)
                annotated = result.plot()
                cv2.line(annotated, start, end, (0, 255, 255), 3)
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
    summary = {
        "kare_sayisi": frame_number,
        "toplam": totals.total(),
        "siniflar": {name: totals[name] for name in sorted(set(names.values()))},
        "agirlik": args.weights,
        "cizgi": args.line,
    }
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{totals.total()} geçiş | {video_path} | {csv_path} | {json_path}")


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
    counting.add_argument("--line", type=float, nargs=4, required=True)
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
