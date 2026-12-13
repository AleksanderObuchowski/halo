#!/usr/bin/env python3
"""Build a leakage-audited Delta3DCTDataset manifest from the v4 CT-RATE pairs."""

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
HOME_DATA = Path.home()
SOURCE = HOME_DATA / "radstral_v7/data/sota_3d/train_delta_3d_v4_tf.jsonl"
DESTINATION = HOME_DATA / "radstral_v11"
OOD = HOME_DATA / "radstral_sota_data"
EVAL_MANIFESTS = (
    REPO / "data/full_3d_ct/eval_delta_3d.jsonl",
    REPO / "data/full_3d_ct/eval.jsonl",
    OOD / "external_ood_eval/lidc_idri.jsonl",
    OOD / "external_ood_eval_ext/abdomen_atlas_heldout/eval.jsonl",
    OOD / "external_ood_eval_ext/totalseg_mri_heldout/eval.jsonl",
)
CT_RATE_PATIENT = re.compile(r"(?:train|valid|test)_\d+(?=_|$)")
PAIR_VOLUME_KEYS = tuple(f"volume_{side}_{field}" for side in "ab" for field in ("id", "path"))

# The first clause describes findings present only on the target, the second
# findings present only on the reference. Both clauses accept a list of any size.
STYLES = {
    "interval_change": (
        "Interval development of {findings}.",
        "Interval resolution of {findings}.",
    ),
    "target_ct": (
        "The target CT now demonstrates {findings}.",
        "No longer seen on the target CT: {findings}.",
    ),
    "new_and_cleared": (
        "New on the comparison CT: {findings}.",
        "Previously seen findings have cleared: {findings}.",
    ),
    "reference_findings": (
        "The comparison scan shows {findings}, absent on the reference scan.",
        "The reference scan showed {findings}, now absent.",
    ),
    "side_by_side": (
        "On side-by-side review, {findings} can now be seen.",
        "On side-by-side review, {findings} can no longer be seen.",
    ),
    "newly_developed": (
        "The CT comparison shows {findings} that developed in the interval.",
        "The CT comparison shows resolution of {findings} seen on the reference scan.",
    ),
    "evident_on_target": (
        "There is new evidence of {findings} on the target CT.",
        "Findings no longer evident on the target CT: {findings}.",
    ),
    "emergent_findings": (
        "Comparison with the reference CT shows emergence of {findings}.",
        "Comparison with the reference CT confirms absence of previously seen {findings}.",
    ),
    "relative_change": (
        "Relative to the reference study, {findings} can now be seen on CT.",
        "Relative to the reference study, {findings} can no longer be detected on CT.",
    ),
    "visible_on_comparison": (
        "The comparison study now shows {findings}.",
        "The comparison study shows disappearance of {findings} seen on the reference CT.",
    ),
    "change_since_reference": (
        "Since the reference scan, {findings} can now be identified.",
        "Since the reference scan, there has been clearance of {findings}.",
    ),
    "documented_difference": (
        "Review of both CTs identifies {findings} only on the target study.",
        "Review of both CTs identifies {findings} only on the reference study.",
    ),
}
COUNTABLE = {
    "hiatal hernia",
    "lung nodule",
    "lung opacity",
    "mosaic attenuation pattern",
    "pericardial effusion",
    "pleural effusion",
    "pulmonary fibrotic sequela",
}


def read_manifest(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows, hashlib.sha256(raw).hexdigest()


def normalize_id(value):
    name = Path(value.replace("\\", "/")).name.casefold()
    return name.removesuffix(".npz").removesuffix(".nii.gz").removesuffix(".nii")


def identities(row, paired):
    volume_keys = PAIR_VOLUME_KEYS if paired else ("id", "volume_id", "volume_path")
    volumes = {normalize_id(row[key]) for key in volume_keys if row.get(key)}
    patients = {
        str(value).strip().casefold()
        for key, value in row.items()
        if value
        and (
            key == "patient_id" or key.startswith("patient_id_") or re.fullmatch(r"(?:volume_)?[ab]_?patient_id", key)
        )
    }
    # Keep CT-RATE split prefixes as part of the patient identifier. Slice,
    # acquisition and reconstruction suffixes are deliberately excluded.
    patients.update(match[0] for volume in volumes if (match := CT_RATE_PATIENT.match(volume)))
    if not volumes or not patients:
        raise ValueError(f"Cannot determine volume and patient IDs for {row.get('id')}")
    return volumes, patients


def evaluation_index():
    index = {}
    stats = {}
    for path in EVAL_MANIFESTS:
        rows, digest = read_manifest(path)
        volumes, patients = set(), set()
        for row in rows:
            row_volumes, row_patients = identities(row, paired=path.name == "eval_delta_3d.jsonl")
            volumes.update(row_volumes)
            patients.update(row_patients)
        index[str(path)] = volumes, patients
        stats[str(path)] = {
            "rows": len(rows),
            "sha256": digest,
            "unique_volume_ids": len(volumes),
            "unique_patient_ids": len(patients),
        }
    return index, stats


def overlap(volumes, patients, index):
    return {
        path: (volumes & eval_volumes, patients & eval_patients)
        for path, (eval_volumes, eval_patients) in index.items()
    }


def finding_list(labels):
    terms = []
    for label in sorted(labels):
        term = label.casefold()
        if term in COUNTABLE:
            term = ("an " if term[0] in "aeiou" else "a ") + term
        terms.append(term)
    if len(terms) <= 2:
        return " and ".join(terms)
    return ", ".join(terms[:-1]) + ", and " + terms[-1]


def render(style, appearing, disappearing):
    return " ".join(
        clause.format(findings=finding_list(labels))
        for clause, labels in zip(STYLES[style], (appearing, disappearing), strict=False)
        if labels
    )


def verify_text(text, style, appearing, disappearing):
    """Read each clause back against its polarity and exact expected findings."""
    remaining = text
    for template, labels in zip(STYLES[style], (appearing, disappearing), strict=False):
        if not labels:
            continue
        before, after = template.split("{findings}")
        match = re.match(re.escape(before) + r"(.+?)" + re.escape(after) + r"(?: |$)", remaining)
        if not match or match[1] != finding_list(labels):
            raise ValueError(f"Direction or finding mismatch: {text}")
        remaining = remaining[match.end() :]
    if remaining:
        raise ValueError(f"Unexpected extra clause: {text}")


def legacy_ba_status(row):
    """Flag explicit wrong-direction cues in legacy prose, leaving ambiguity visible."""
    ba = row.get("delta_text_ba_rich")
    if not ba:
        return "missing"
    normalized_ba = " ".join(ba.casefold().split()).rstrip(".")
    ab = row.get("delta_text_ab_rich") or ""
    if normalized_ba == " ".join(ab.casefold().split()).rstrip("."):
        return "identical_to_ab"
    evidence = 0
    for appearing, labels in ((True, row["removed_labels"]), (False, row["added_labels"])):
        for label in labels:
            finding = r"(?:an? |the )?" + re.escape(label.casefold()) + r"s?\b"
            appeared = (
                r"\b(?:new(?:ly (?:developed|identified|evident|seen))?|"
                r"(?:interval )?(?:development|appearance|emergence) of)\s+" + finding,
                finding + r"\s+(?:has |have )?(?:developed|appeared|emerged|newly developed|"
                r"newly appeared|is now present|is now evident)\b",
                finding + r"\s+(?:that |which )?(?:was|were) (?:not (?:seen|present)|absent)"
                r" (?:on|in|from) the (?:baseline|prior|earlier|reference|previous)\b",
                r"\bnow (?:shows|demonstrates|reveals)\s+" + finding,
            )
            disappeared = (
                r"\b(?:(?:interval |complete )?(?:resolution|clearance|removal) of\s+"
                r"(?:previously (?:seen|noted|demonstrated) )?|no (?:residual |remaining ))" + finding,
                finding + r"\s+(?:(?:has |have )?(?:completely )?(?:resolved|cleared)|"
                r"(?:is |are )?(?:no longer (?:seen|present|visible|visualized|identified)|now absent))\b",
                r"\bno longer (?:shows|demonstrates|reveals)\s+" + finding,
            )
            new = any(re.search(pattern, ba.casefold()) for pattern in appeared)
            gone = any(re.search(pattern, ba.casefold()) for pattern in disappeared)
            if gone if appearing else new:
                return "wrong_direction_cue"
            evidence += new if appearing else gone
    if evidence == len(row["added_labels"]) + len(row["removed_labels"]):
        return "all_labels_have_expected_cues"
    return "inconclusive"


def verify_loader(manifest, seed):
    import numpy as np  # noqa: PLC0415 - optional preprocessing dependency
    import torch  # noqa: PLC0415 - optional preprocessing dependency

    from halo.trainers.multimodal_embedding import datasets  # noqa: PLC0415 - optional preprocessing dependency

    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Use the trainer's frame count and augmentation. A separate data_dir
    # exercises the absolute-path contract used when the trainer opens a manifest.
    dataset = datasets.Delta3DCTDataset(SOURCE.parent, str(manifest), num_frames=16, augment=True)
    indices = random.Random(seed).sample(range(len(dataset)), 20)
    for idx in indices:
        row = dataset.rows[idx]
        for draw, suffix in ((0.0, "_rich"), (0.99, "")):
            # Two crop and two intensity decisions precede text selection.
            decisions = [random.random() for _ in range(4)] + [draw]
            with patch.object(datasets.random, "random", side_effect=decisions):
                item = dataset[idx]
            for direction in ("ab", "ba"):
                field = f"delta_text_{direction}"
                if item[field] != row[field + suffix]:
                    raise ValueError(f"Unexpected dataset text for {row['id']}: {field}")
            expected_key = f"+{','.join(sorted(row['added_labels']))}|-{','.join(sorted(row['removed_labels']))}"
            if item["delta_key"] != expected_key:
                raise ValueError(f"Incorrect delta_key for {row['id']}")
            for side in "ab":
                frames = item[f"frames_{side}"]
                if (
                    item[f"id_{side}"] != row[f"volume_{side}_path"]
                    or frames.device.type != "cpu"
                    or frames.ndim != 4
                    or frames.shape[0] != 16
                ):
                    raise ValueError(f"Invalid volume load for {row['id']}, side {side}")
    return {
        "rows": len(indices),
        "getitem_calls": 2 * len(indices),
        "text_branches": ["rich", "standard"],
        "frames": 16,
        "augment": True,
        "device": "cpu",
        "indices": indices,
        "status": "passed",
    }


def build(args):
    rows, input_digest = read_manifest(args.source)
    index, manifest_stats = evaluation_index()
    rng = random.Random(args.seed)
    legacy_counts = Counter()
    leakage = {path: Counter() for path in index}
    templates = {kind: Counter() for kind in ("standard", "rich")}
    excluded = 0
    clean_rows = []
    samples_by_shape = defaultdict(list)
    checked_paths = set()
    for row in rows:
        legacy_counts[legacy_ba_status(row)] += 1
        volumes, patients = identities(row, paired=True)
        matches = overlap(volumes, patients, index)
        for path, (volume_hits, patient_hits) in matches.items():
            leakage[path]["volume_overlap_rows"] += bool(volume_hits)
            leakage[path]["patient_overlap_rows"] += bool(patient_hits)
        if any(volume_hits or patient_hits for volume_hits, patient_hits in matches.values()):
            excluded += 1
            continue

        added, removed = row["added_labels"], row["removed_labels"]
        if not (added or removed) or set(added) & set(removed):
            raise ValueError(f"Invalid delta labels for {row['id']}")
        for side in "ab":
            field = f"volume_{side}_path"
            volume_path = args.source.parent.absolute() / row[field]
            if volume_path not in checked_paths:
                if not volume_path.is_file():
                    raise FileNotFoundError(volume_path)
                checked_paths.add(volume_path)
            row[field] = str(volume_path)

        sample = {key: row[key] for key in ("id", "added_labels", "removed_labels")}
        for (kind, suffix), style in zip(
            (("standard", ""), ("rich", "_rich")), rng.sample(list(STYLES), 2), strict=False
        ):
            templates[kind][style] += 1
            for direction, appearing, disappearing in (("ab", added, removed), ("ba", removed, added)):
                text = render(style, appearing, disappearing)
                verify_text(text, style, appearing, disappearing)
                field = f"delta_text_{direction}{suffix}"
                row[field] = sample[field] = text
            sample[f"{kind}_style"] = style
        samples_by_shape[len(added), len(removed)].append(sample)
        clean_rows.append(row)

    if not clean_rows:
        raise ValueError("No rows passed the leakage audit")
    for row in clean_rows:
        if any(v or p for v, p in overlap(*identities(row, paired=True), index).values()):
            raise ValueError(f"Output leakage for {row['id']}")

    sample_rng = random.Random(args.seed)
    samples = [
        sample
        for group in sorted(samples_by_shape)
        for sample in sample_rng.sample(samples_by_shape[group], min(2, len(samples_by_shape[group])))
    ]
    audit = {
        "input": str(args.source),
        "input_sha256": input_digest,
        "output": str(args.output),
        "seed": args.seed,
        "input_rows": len(rows),
        "output_rows": len(clean_rows),
        "excluded_leakage_rows": excluded,
        "output_volume_overlap_rows": 0,
        "output_patient_overlap_rows": 0,
        "manifests": {
            path: {
                **stats,
                "input_overlap": leakage[path],
                "output_volume_overlap_rows": 0,
                "output_patient_overlap_rows": 0,
            }
            for path, stats in manifest_stats.items()
        },
        "legacy_ba_rich_corrupted_or_inverted_detected": (
            legacy_counts["identical_to_ab"] + legacy_counts["wrong_direction_cue"]
        ),
        "legacy_ba_rich_counts": dict(sorted(legacy_counts.items())),
        "legacy_ba_rich_detection_method": (
            "Normalized identical AB/BA or a label-adjacent cue contradicting BA polarity. "
            "Free-text heuristic, subject to ambiguous referents, paraphrases and cue scope. "
            "Every retained row's four text fields are regenerated from structured labels."
        ),
        "direction_verified_rows": len(clean_rows),
        "template_distribution": templates,
        "sanity_checked_pairs": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as handle:
        staged = Path(handle.name)
        try:
            for row in clean_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.close()
            if args.verify_loader:
                audit["dataset_smoke_test"] = verify_loader(staged.absolute(), args.seed)
            staged.replace(args.output)
        finally:
            staged.unlink(missing_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DESTINATION / "data/train_delta_3d_v11_clean.jsonl")
    parser.add_argument("--audit", type=Path, default=DESTINATION / "audit_v11_delta3d_clean.json")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--verify-loader", action="store_true", help="Load 20 rows using the halo environment.")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
