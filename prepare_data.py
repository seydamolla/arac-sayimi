"""Prepare YOLO data from public starter archives or an SDL YOLO export."""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
BUNDLED = ROOT / "data/sources"
NAMES = ["car", "bicycle", "motorcycle", "e_scooter", "bus", "truck"]
COCO_IDS = {2: 0, 1: 1, 3: 2, 5: 4, 7: 5}
SDL_IDS = {
    "car": 0,
    "suv": 0,
    "cyclist": 1,
    "bicycle": 1,
    "motorcycle": 2,
    "e-scooter": 3,
    "e_scooter": 3,
    "bus": 4,
    "truck": 5,
    "delivery_van": 5,
}
COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
SCOOTER_URL = (
    "https://huggingface.co/datasets/UniqueData/electric-scooters-tracking/"
    "resolve/c6f8349c268047bcb5998c193ff008bf7845b95f/data/"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def fetch(url: str, destination: Path) -> Path:
    """Download an archive and cache it only after validating its container."""
    for source in (BUNDLED / destination.name, destination):
        if source.exists():
            with ZipFile(source):
                return source
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    print(f"İndiriliyor: {destination.name}", flush=True)
    try:
        with urlopen(url, timeout=90) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with ZipFile(partial):
            pass
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def images(archive: ZipFile) -> list[PurePosixPath]:
    """List input images only, excluding annotated previews and macOS metadata."""
    paths = (PurePosixPath(name) for name in archive.namelist())
    return sorted(
        (
            path
            for path in paths
            if "images" in path.parts
            and "__MACOSX" not in path.parts
            and path.suffix.lower() in IMAGE_SUFFIXES
            and not path.name.startswith(".")
        ),
        key=lambda path: path.as_posix(),
    )


def parallel_label(image: PurePosixPath) -> str:
    """Return the YOLO label member corresponding to an image member."""
    chunks = list(image.with_suffix(".txt").parts)
    chunks[chunks.index("images")] = "labels"
    return PurePosixPath(*chunks).as_posix()


def remap(text: str, mapping: dict[int, int]) -> list[str]:
    """Validate and convert five-column detection labels to target class IDs."""
    result = []
    for row in text.splitlines():
        if not row.strip():
            continue
        cls, x, y, width, height = row.split()
        values = tuple(map(float, (x, y, width, height)))
        if not all(0 <= value <= 1 for value in values) or not (
            values[2] and values[3]
        ):
            raise ValueError(f"Geçersiz YOLO kutusu: {row}")
        new_class = mapping.get(int(cls))
        if new_class is not None:
            result.append(f"{new_class} {x} {y} {width} {height}")
    return result


def write_sample(
    destination: Path, split: str, name: str, image: bytes, labels: list[str]
) -> None:
    """Write one sample with safe, generated file names."""
    (destination / "images" / split / name).write_bytes(image)
    label = destination / "labels" / split / Path(name).with_suffix(".txt")
    label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")


def read_label(archive: ZipFile, photo: PurePosixPath) -> str:
    """Read the matching label, accepting missing background labels."""
    try:
        return archive.read(parallel_label(photo)).decode("utf-8-sig")
    except KeyError:
        return ""


def starter_coco(source: Path, destination: Path) -> None:
    """Keep positive vehicle samples and put some examples aside for validation."""
    with ZipFile(source) as archive:
        labeled = [
            (photo, remap(read_label(archive, photo), COCO_IDS))
            for photo in images(archive)
        ]
        positives = [(photo, labels) for photo, labels in labeled if labels]
        random.Random(42).shuffle(positives)
        group: dict[int, list[PurePosixPath]] = defaultdict(list)
        for photo, labels in positives:
            for cls in {int(row.split()[0]) for row in labels}:
                group[cls].append(photo)
        training_only = {photos[0] for photos in group.values()}
        validation = {
            choice
            for photos in group.values()
            if (choice := next((p for p in photos if p not in training_only), None))
            is not None
        }
        for index, (photo, labels) in enumerate(positives):
            split = "val" if photo in validation else "train"
            write_sample(
                destination,
                split,
                f"coco_{index:04}{photo.suffix.lower()}",
                archive.read(photo.as_posix()),
                labels,
            )


def box_label(box: ElementTree.Element, width: int, height: int) -> str | None:
    """Convert a visible CVAT box to a clipped normalized scooter box."""
    if box.get("outside", "0") == "1":
        return None
    x1 = min(width, max(0, float(box.attrib["xtl"])))
    y1 = min(height, max(0, float(box.attrib["ytl"])))
    x2 = min(width, max(0, float(box.attrib["xbr"])))
    y2 = min(height, max(0, float(box.attrib["ybr"])))
    if x2 <= x1 or y2 <= y1:
        return None
    return (
        f"3 {(x1 + x2) / (2 * width):.7f} {(y1 + y2) / (2 * height):.7f} "
        f"{(x2 - x1) / width:.7f} {(y2 - y1) / height:.7f}"
    )


def starter_scooter(source: Path, destination: Path, split: str) -> None:
    """Convert a complete CVAT scooter sequence while keeping its split intact."""
    with ZipFile(source) as archive:
        annotation = next(
            n for n in archive.namelist() if n.endswith("annotations.xml")
        )
        root = ElementTree.fromstring(archive.read(annotation))
        boxes: dict[int, list[ElementTree.Element]] = defaultdict(list)
        for track in root.findall("track"):
            if track.get("label") == "electric_scooter":
                for box in track.findall("box"):
                    boxes[int(box.attrib["frame"])].append(box)
        if not boxes:
            raise ValueError(f"Scooter kutusu bulunamadı: {source.name}")
        written = 0
        for index, photo in enumerate(images(archive)):
            if index not in boxes:
                continue
            raw = archive.read(photo.as_posix())
            with Image.open(BytesIO(raw)) as image:
                labels = [
                    label
                    for box in boxes[index]
                    if (label := box_label(box, image.width, image.height)) is not None
                ]
            if labels:
                write_sample(
                    destination,
                    split,
                    f"{source.stem}_{index:04}{photo.suffix.lower()}",
                    raw,
                    labels,
                )
                written += 1
        if not written:
            raise ValueError(f"Scooter kareleri eşleştirilemedi: {source.name}")


def import_sdl(source: Path, destination: Path) -> None:
    """Import an SDL YOLOv11 export, grouping duplicate originals before splitting."""
    with ZipFile(source) as archive:
        config_member = next(
            n for n in archive.namelist() if Path(n).name == "data.yaml"
        )
        names = yaml.safe_load(archive.read(config_member))["names"]
        indexed = enumerate(names) if isinstance(names, list) else names.items()
        mapping = {
            int(cls): SDL_IDS[name.lower()]
            for cls, name in indexed
            if name.lower() in SDL_IDS
        }
        if set(mapping.values()) != set(range(len(NAMES))):
            raise ValueError("SDL ZIP'inde beklenen altı sınıfın tamamı bulunamadı.")
        groups: dict[str, list[PurePosixPath]] = defaultdict(list)
        for photo in images(archive):
            groups[photo.stem.split(".rf.", 1)[0]].append(photo)
        if len(groups) < 10:
            raise ValueError("ZIP'te yeterli etiketli görüntü bulunamadı.")
        keys = sorted(groups)
        random.Random(42).shuffle(keys)
        boundary = max(1, round(len(keys) * 0.15))
        for index, key in enumerate(keys):
            split = "val" if index < boundary else "train"
            for copy, photo in enumerate(groups[key]):
                labels = remap(read_label(archive, photo), mapping)
                write_sample(
                    destination,
                    split,
                    f"sdl_{index:05}_{copy:02}{photo.suffix.lower()}",
                    archive.read(photo.as_posix()),
                    labels,
                )


def finalize(path: Path) -> None:
    """Write the portable configuration and verify usable class labels."""
    summary = {}
    for split in ("train", "val"):
        counts: Counter[int] = Counter()
        entries = list((path / "labels" / split).glob("*.txt"))
        for label in entries:
            counts.update(
                int(row.split()[0])
                for row in label.read_text(encoding="utf-8").splitlines()
            )
        if not entries or not counts or (split == "train" and counts[3] < 1):
            raise ValueError(f"{split} bölümünde geçerli etiket bulunamadı.")
        summary[split] = {
            "görüntü": len(entries),
            "kutular": {name: counts[index] for index, name in enumerate(NAMES)},
        }
    config = {"train": "images/train", "val": "images/val", "names": NAMES}
    (path / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (path / "veri_ozeti.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    """Build a requested dataset in a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="SDL v3 YOLOv11 ZIP dosyası")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/downloads")
    parser.add_argument("--output", type=Path, default=ROOT / "data/training")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Çıktı klasörü zaten var. --output ile yeni bir ad ver.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            dir=args.output.parent, prefix="hazirlaniyor-"
        ) as scratch:
            staging = Path(scratch) / "dataset"
            for folder in ("images", "labels"):
                for split in ("train", "val"):
                    (staging / folder / split).mkdir(parents=True)
            if args.archive:
                import_sdl(args.archive, staging)
            else:
                starter_coco(fetch(COCO_URL, args.cache / "coco128.zip"), staging)
                for number, split in (("01", "train"), ("03", "val")):
                    filename = f"video_{number}.zip"
                    starter_scooter(
                        fetch(SCOOTER_URL + filename, args.cache / filename),
                        staging,
                        split,
                    )
            finalize(staging)
            staging.rename(args.output)
    except (OSError, ValueError, BadZipFile, KeyError, StopIteration) as error:
        parser.exit(2, f"Veri hazırlanamadı: {error}\n")


if __name__ == "__main__":
    main()
