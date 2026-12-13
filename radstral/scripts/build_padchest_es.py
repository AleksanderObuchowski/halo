"""Join the official BIMCV Spanish reports to the frozen English PadChest-GR cohort."""

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

from build_external_ood_eval import DatasetBuild, TrainingAudit, normalized
from external_ood_metrics import read_jsonl, save_json
from PIL import Image

FROZEN_MANIFEST_SHA256 = "50028de929d41b3984e0ff0b5829b3eb8e1cb8a3909f2cf16c267832bfc4c978"


def audit_frozen(english, frozen, audit):
    patients = {patient for _, patient in audit.patients}
    checks = Counter({"image_id": 0, "patient_id": 0, "report_en": 0, "frozen_image_perceptual_hash": 0})
    for row in frozen:
        checks["image_id"] += row["id"] in audit.ids
        checks["patient_id"] += str(row["patient_id"]) in patients
        checks["report_en"] += normalized(row["report_en"]) in audit.texts
        with Image.open(english.parent / row["image"]) as image:
            checks["frozen_image_perceptual_hash"] += audit.matches(image)
    return {
        "n": len(frozen),
        "unique_released_patients": len({row["patient_id"] for row in frozen}),
        "overlapping_rows": dict(checks),
        "training_manifests_sha256": audit.manifests,
        "english_manifest_sha256": FROZEN_MANIFEST_SHA256,
    }


def build(english, frozen, annotations, master, images, out_dir, audit):
    frozen_by_id = {row["id"]: row for row in frozen}
    frozen_patients = {str(row["patient_id"]) for row in frozen}
    frozen_by_jpeg = {}
    for row in frozen:
        jpeg = english.parent / row["image"]
        checksum = sha256(jpeg.read_bytes()).hexdigest()
        if checksum in frozen_by_jpeg:
            raise ValueError("Frozen cohort JPEGs have duplicate content")
        frozen_by_jpeg[checksum] = row
    patient_by_image = {}
    with master.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            image, patient = record["ImageID"], record["PatientID"]
            if patient_by_image.setdefault(image, patient) != patient:
                raise ValueError(f"Inconsistent patient IDs for {image}")

    train_patients = {patient for _, patient in audit.patients}
    matches = {}
    method_counts = Counter()
    with tempfile.TemporaryDirectory(prefix="padchest-es-") as directory:
        stage = Path(directory)
        builder = DatasetBuild("padchest_gr", stage, stage, audit)
        for record in json.loads(annotations.read_text(encoding="utf-8-sig")):
            image = record["ImageID"]
            if Path(image).name != image:
                raise ValueError(f"Expected an image basename, got {image}")
            patient = patient_by_image[image]
            # Preselect only patients represented in the existing English cohort.
            if patient not in frozen_patients:
                continue
            data = (images / image).read_bytes()
            raw_hash = sha256(data).hexdigest()
            jpg = builder.save_image(raw_hash, data, patient=patient)
            if jpg is None:
                continue
            staged_jpeg = stage / jpg
            checksum = sha256(staged_jpeg.read_bytes()).hexdigest()
            staged_jpeg.unlink()
            row = frozen_by_id.get(raw_hash, frozen_by_jpeg.get(checksum))
            if row is None:
                continue
            if row["id"] in matches or str(row["patient_id"]) != patient:
                raise ValueError(f"Ambiguous or mismatched official identity for {row['id']}")
            report_es = " ".join(finding["sentence_es"].strip() for finding in record["findings"])
            if not normalized(report_es):
                raise ValueError(f"Empty official Spanish report for {image}")
            if (
                patient in train_patients
                or {str(image), Path(image).stem, raw_hash, row["id"], str(record["StudyID"])} & audit.ids
                or any(normalized(report) in audit.texts for report in (report_es, row["report_en"]))
            ):
                raise ValueError(f"Training overlap for {row['id']}")
            original = (english.parent / row["image"]).resolve()
            original_jpeg_sha = sha256(original.read_bytes()).hexdigest()
            matches[row["id"]] = dict(
                row,
                image=os.path.relpath(original, out_dir.resolve()),
                image_sha256=original_jpeg_sha,
                report_es=report_es,
                official_image_id=image,
                official_study_id=str(record["StudyID"]),
            )
            method_counts["raw_sha256" if raw_hash in frozen_by_id else "reproduced_jpeg_sha256"] += 1
    if matches.keys() != frozen_by_id.keys():
        raise ValueError(f"Only {len(matches)}/558 images passed the official join and training overlap audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "padchest_gr_es.jsonl"
    stage = manifest.with_suffix(".tmp")
    with stage.open("w", encoding="utf-8") as stream:
        for row in frozen:
            stream.write(json.dumps(matches[row["id"]], ensure_ascii=False) + "\n")
    stage.replace(manifest)
    save_json(
        out_dir / "padchest_gr_es.stats.json",
        {
            "source": "https://bimcv.cipf.es/bimcv-projects/padchest-gr/",
            "eval_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
            "english_cohort_sha256": sha256(english.read_bytes()).hexdigest(),
            "official_annotations_sha256": sha256(annotations.read_bytes()).hexdigest(),
            "official_master_table_sha256": sha256(master.read_bytes()).hexdigest(),
            "cases": len(matches),
            "patients": len({row["patient_id"] for row in frozen}),
            "join_methods": dict(method_counts),
            "training_manifests_sha256": audit.manifests,
            "train_patient_id_overlap": 0,
            "train_image_or_study_id_overlap": 0,
            "train_report_overlap": 0,
            "train_perceptual_image_overlap": 0,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english-manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--master-table", type=Path)
    parser.add_argument("--images", type=Path, help="Official BIMCV PadChest_GR PNG directory")
    parser.add_argument("--audit-only", action="store_true", help="Audit the existing English cohort")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, action="append", required=True)
    args = parser.parse_args()
    if not args.audit_only and not all((args.annotations, args.master_table, args.images)):
        parser.error("Provide official --annotations, --master-table, and --images or run --audit-only")
    english = args.english_manifest
    if sha256(english.read_bytes()).hexdigest() != FROZEN_MANIFEST_SHA256:
        raise ValueError("Expected the exact original 558-row PadChest-GR evaluation manifest")
    frozen = read_jsonl(english)
    audit = TrainingAudit(args.train_manifest)
    stats = audit_frozen(english, frozen, audit)
    save_json(args.out_dir / "padchest_gr_frozen_inputs.stats.json", stats)
    if not args.audit_only:
        if any(stats["overlapping_rows"].values()):
            raise ValueError(f"The frozen cohort fails the training overlap audit: {stats['overlapping_rows']}")
        build(english, frozen, args.annotations, args.master_table, args.images, args.out_dir, audit)


if __name__ == "__main__":
    main()
