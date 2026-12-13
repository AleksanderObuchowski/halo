"""Audit local Radstral inputs and write deterministic identity-disjoint splits."""

import csv
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HOME = Path.home()
OUT = HOME / "radstral_v12"
SOTA = HOME / "radstral_sota_data"
EVAL = HOME / "radstral_eval_data"
V7 = HOME / "radstral_v7"
V9 = HOME / "radstral_v9"
V11 = HOME / "radstral_v11"
TWO = V7 / "data/sota_2d"
THREE = V7 / "data/sota_3d"
WORLD_CLASS_CT = Path(__file__).resolve().parents[2] / "data/heldout_eval_3d_ct"
SEED = 2026
INPUTS = {
    "2d": TWO / "train_v7.jsonl",
    "3d": THREE / "train_v7.jsonl",
    "spatial": V9 / "data/spatial_cf_pairs_v9.jsonl",
    "bhsd": V9 / "data/bhsd_slice_labels_v9.json",
    "seg": V11 / "masks/seg_v11_train.jsonl",
    "delta_3d": V11 / "data/train_delta_3d_v11_clean.jsonl",
    "delta_2d": TWO / "train_delta_pairs_v4_tf.jsonl",
}
FILES = {
    "image",
    "image_path",
    "volume_path",
    "nifti_path",
    "npz_path",
    "source_path",
    "img1",
    "img2",
    "image_a",
    "image_b",
    "volume_a_path",
    "volume_b_path",
    "mask_path",
    "left_mask_path",
    "right_mask_path",
    "File Path",
    "VolumeName",
}
MEDIA = FILES - {"mask_path", "left_mask_path", "right_mask_path"}
ID_FIELDS = {
    "id",
    "image_id",
    "source_image_id",
    "id1",
    "id2",
    "volume_id",
    "volume_a_id",
    "volume_b_id",
    "source_volume_id",
    "image_id1",
    "image_id2",
}
REQUIRED_MEDIA = {
    "2d": {"image"},
    "3d": {"volume_path"},
    "seg": {"image"},
    "bhsd": {"volume_path"},
    "spatial": {"img1", "img2"},
    "delta_2d": {"image_a", "image_b"},
    "delta_3d": {"volume_a_path", "volume_b_path"},
}
ALIASES = {
    "chexlocalize": "chexpert",
    "medreco": "ct_rate",
    "grazpedwri_dx": "grazpedwri",
    "abdomen_atlas_heldout": "abdomen_atlas",
    "totalseg_mri_heldout": "totalseg_mri",
    "head_ct_bhsd": "bhsd",
    "cxr_lungs": "shenzhen_lungs",
    "siim_pneumo": "siim_pneumothorax",
}
PLACEHOLDERS = {"", "none", "null", "nan", "n/a"}
MRI = re.compile(r"\b(?:mri|magnetic resonance|flair|t[12][- ]weighted)\b", re.I)
CT = re.compile(
    r"\b(?:computed tomography|(?:chest|abdominal|head|noncontrast) ct|"
    r"hounsfield(?: units)?|ground[- ]glass opacit\w*)\b",
    re.I,
)
XR = re.compile(r"\b(?:chest radiograph|chest x[- ]ray)\b", re.I)
FOCAL_ABSENT = re.compile(
    r"\b(?:no (?:focal )?(?:lesion|mass|nodule)s? (?:is |are )?"
    r"(?:seen|identified|detected)|no focal lesions?\b)",
    re.I,
)


def records(path):
    if path.suffix == ".json":
        yield from json.loads(path.read_text())
    elif path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            yield from csv.DictReader(file)
    else:
        with path.open() as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)


def stem(value):
    name = Path(str(value).replace("\\", "/")).name.lower()
    return re.sub(r"\.(?:nii\.gz|nii|npz|npy|jpg|jpeg|png|dcm|webp)$", "", name)


def source_name(source):
    return ALIASES.get(source, source)


def infer_source(row, default):
    if row.get("source"):
        return source_name(row["source"])
    for field in sorted(MEDIA):
        value = row.get(field)
        if not isinstance(value, str):
            continue
        parts = Path(value).parts
        for anchor in ("train_images", "images", "volumes"):
            if anchor in parts and parts.index(anchor) + 2 < len(parts):
                return source_name(parts[parts.index(anchor) + 1])
    return source_name(default)


@lru_cache(maxsize=160_000)
def locate(base, value):
    path = Path(value)
    candidates = (
        (path,)
        if path.is_absolute()
        else (
            base / path,
            V7 / path,
            V11 / path,
            THREE / path,
            base.parent / path,
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve()), True
    return str(candidates[0].resolve()), False


def assets(row):
    return {
        key: value
        for key, value in row.items()
        if isinstance(value, str) and (key in FILES or key.endswith("_mask_path"))
    }


def identity(row, base, default, links):
    source = infer_source(row, default)
    keys = set()
    for field, value in assets(row).items():
        if field in MEDIA and value.strip().lower() not in PLACEHOLDERS:
            item_source = infer_source({field: value}, source)
            path, _ = locate(base, value)
            keys.update({("path", path), ("image", item_source, stem(value))})
            keys.update(links.get((item_source, stem(value)), ()))
    for field in ID_FIELDS:
        value = row.get(field)
        if value is not None and str(value).strip().lower() not in PLACEHOLDERS:
            token = str(value).lower().split(":", 1)[-1]
            keys.add(("image", source, stem(token)))
            keys.add(("id", source, token))
    for field, value in row.items():
        if field.startswith("patient_id") and value is not None:
            token = str(value).strip().lower()
            if token not in PLACEHOLDERS:
                keys.add(("patient", source, token))
    for _, _, image in (key for key in list(keys) if key[0] == "image"):
        pattern = {
            "nih14": r"(\d{8})_\d{3}",
            "ct_rate": r"((?:train|valid)_\d+)_[a-z]_\d+",
            "bhsd": r"bhsd_(id_[0-9a-f]+)_id_.*",
            "amos22_mri": r"(amos_\d+)(?:_z\d+)?",
            "amos22_ct": r"(amos_\d+)(?:_z\d+)?",
        }.get(source)
        match = re.fullmatch(pattern, image) if pattern else None
        if match:
            patient = str(int(match[1])) if source == "nih14" else match[1]
            keys.add(("patient", source, patient))
    return keys


def build_eval_index():
    paths = set()
    for root in (SOTA / "external_ood_eval", SOTA / "external_ood_eval_ext", EVAL):
        paths.update(root.rglob("*.jsonl"))
        paths.update(root.rglob("*manifest.json"))
    paths.update((EVAL / "medreco/retrieval").glob("*/test_csv/*.csv"))
    paths.add(EVAL / "medreco/dataset/metadata/validation_metadata.csv")
    paths.update((SOTA / "sota_2d").glob("eval*.jsonl"))
    paths.update(TWO.glob("eval*.jsonl"))
    paths.update((SOTA / "sota_3d").glob("eval*.jsonl"))
    paths.update(THREE.glob("eval*.jsonl"))
    paths.update(WORLD_CLASS_CT.glob("eval*.jsonl"))
    index = defaultdict(set)
    coverage = {}
    for path in sorted(paths):
        default = path.stem if path.parent.name == "external_ood_eval" else path.parent.name
        if path.name.startswith("eval_nih14"):
            default = "nih14"
        if "medreco" in path.parts or path.parent in (WORLD_CLASS_CT, THREE, SOTA / "sota_3d"):
            default = "ct_rate"
        base = path.parent.parent if path.parent.parent.name == "external_ood_eval_ext" else path.parent
        count = linked = patient_rows = 0
        for row in records(path):
            count += 1
            keys = identity(row, base, default, {})
            linked += bool(keys)
            patient_rows += any(key[0] == "patient" for key in keys)
            for key in keys:
                index[key].add(str(path))
        coverage[str(path)] = {"rows": count, "identity_rows": linked, "patient_identity_rows": patient_rows}
    return index, coverage


def text_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from text_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from text_values(item)
    elif value is None or isinstance(value, str):
        yield value


def labels(row, *fields):
    return {re.sub(r"[_ -]+", " ", str(label).strip().lower()) for field in fields for label in (row.get(field) or [])}


def findings(row, kind):
    modality = str(row.get("modality", "CT" if kind == "delta_3d" else "")).lower()
    mri = "mri" in modality or "magnetic resonance" in modality
    radiograph = modality in {"radiograph", "cxr", "x-ray"}
    ct = bool(re.search(r"\bct\b|_ct$", modality))
    for field, value in row.items():
        if not (re.search(r"text|caption|localized|hard_neg|region_reports", field) and field != "context"):
            continue
        for item in text_values(value):
            if item is None or item.strip().lower() in PLACEHOLDERS:
                yield "placeholder", field
            elif (
                mri
                and (CT.search(item) or XR.search(item))
                or radiograph
                and (MRI.search(item) or re.search(r"\bchest CT\b", item))
                or ct
                and (MRI.search(item) or XR.search(item))
            ):
                yield "possible_modality_mismatch", field
    pos = labels(row, "pos_labels", "extra_pos_labels", "abdomen_pos_labels", "mri_pos_labels", "pos_masks")
    neg = labels(row, "neg_labels", "extra_neg_labels", "abdomen_neg_labels", "mri_neg_labels", "neg_concepts")
    conflicts = (pos & neg) | (
        labels(row, "added_findings", "added_labels") & labels(row, "removed_findings", "removed_labels")
    )
    if conflicts:
        yield "contradictory_labels", sorted(conflicts)
    if kind == "delta_2d":
        before, after = labels(row, "pos_a"), labels(row, "pos_b")
        added, removed = labels(row, "added_findings"), labels(row, "removed_findings")
        if added != after - before or removed != before - after:
            yield "delta_label_inconsistency", "added/removed findings differ from endpoint label sets"
    focal = {label for label in pos if re.search(r"\b(?:lesion|tumor|mass|nodule)\b", label)}
    if focal and (
        pos & {"no lesion", "no finding", "normal"}
        or any(FOCAL_ABSENT.search(row.get(field) or "") for field in ("text_long", "text_short"))
    ):
        yield "possible_focal_contradiction", sorted(focal)


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def component_split(items, fractions):
    # Every identity in a row is linked, including both endpoints of pairs.
    parent = list(range(len(items)))
    owner = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (_, keys, _) in enumerate(items):
        for key in sorted(keys):
            parent[root(i)] = root(owner.setdefault(key, i))
    components = defaultdict(list)
    for i, item in enumerate(items):
        components[root(i)].append(item)
    groups = list(components.values())
    rng = random.Random(SEED)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    total = Counter(item[2] for item in items)
    targets = {key: max(1, round(count * fractions[key[0]])) for key, count in total.items()}
    val_counts = Counter()
    train_groups, val_groups = [], []
    for group in groups:
        counts = Counter(item[2] for item in group)
        # Compare normalized squared deviations across strata to preserve rare axes.
        gain = sum((2 * (targets[key] - val_counts[key]) - n) * n / targets[key] ** 2 for key, n in counts.items())
        if gain > 0 and all(val_counts[key] + n < total[key] for key, n in counts.items()):
            val_groups.append(group)
            val_counts.update(counts)
        else:
            train_groups.append(group)
    # A giant component can consume nearly an entire axis. Fill the row budget
    # with whole spatial-only components while keeping segmentation fixed.
    spatial_target = round(sum(n for (kind, _), n in total.items() if kind == "spatial") * fractions["spatial"])
    remaining = spatial_target - sum(n for (kind, _), n in val_counts.items() if kind == "spatial")
    movable = [
        (i, Counter(item[2] for item in group))
        for i, group in enumerate(train_groups)
        if len(group) <= remaining and all(item[2][0] == "spatial" for item in group)
    ]
    moved = set()
    while remaining and movable:
        # Among components that fit, prefer the largest improvement per row
        # in relative stratum balance, allowing deficits on other axes to compensate.
        index, counts = max(
            movable,
            key=lambda entry: (
                sum((2 * (targets[key] - val_counts[key]) - n) * n / targets[key] ** 2 for key, n in entry[1].items())
                / len(train_groups[entry[0]])
            ),
        )
        val_groups.append(train_groups[index])
        moved.add(index)
        val_counts.update(counts)
        remaining -= len(train_groups[index])
        movable = [
            (i, c)
            for i, c in movable
            if i != index
            and len(train_groups[i]) <= remaining
            and all(val_counts[key] + n < total[key] for key, n in c.items())
        ]
    train = [item for i, group in enumerate(train_groups) if i not in moved for item in group]
    val = [item for group in val_groups for item in group]
    largest_strata = Counter(item[2] for item in groups[0])
    return train, val, [len(group) for group in groups], total - largest_strata


def write_splits(report, candidates, specs, test_index):
    fractions = {kind: spec[0] for kind, spec in specs.items()}
    train, val, sizes, outside_largest = component_split(candidates, fractions)
    global_train_keys = set().union(*(item[1] for item in train))
    global_val_keys = set().union(*(item[1] for item in val))
    assert not global_train_keys & global_val_keys
    assert not (global_train_keys | global_val_keys) & test_index.keys()
    report["joint_split"] = {
        "components": len(sizes),
        "largest_components": sizes[:10],
        "train_val_patient_overlap": 0,
        "train_val_image_id_and_path_overlap": 0,
        "test_overlap": 0,
    }
    for kind, (fraction, train_name, val_name) in specs.items():
        train_items = [item for item in train if item[2][0] == kind]
        val_items = [item for item in val if item[2][0] == kind]
        train_keys = set().union(*(item[1] for item in train_items))
        val_keys = set().union(*(item[1] for item in val_items))
        assert train_items and val_items, kind
        assert not train_keys & val_keys, kind
        assert not (train_keys | val_keys) & test_index.keys(), kind
        for name, items in ((train_name, train_items), (val_name, val_items)):
            target = OUT / "data" / f"{name}.jsonl"
            temporary = target.with_suffix(".tmp")
            with temporary.open("w") as file:
                for row, _, _ in items:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(target)
        report["splits"][kind].update(
            {
                "target_validation_fraction": fraction,
                "actual_validation_fraction": len(val_items) / (len(train_items) + len(val_items)),
                "train_rows": len(train_items),
                "val_rows": len(val_items),
                "train_by_stratum": Counter(item[2][1] for item in train_items),
                "val_by_stratum": Counter(item[2][1] for item in val_items),
                "train_patients": sum(k[0] == "patient" for k in train_keys),
                "val_patients": sum(k[0] == "patient" for k in val_keys),
                "outside_largest_component_by_stratum": {
                    stratum: n for (task, stratum), n in outside_largest.items() if task == kind
                },
                "train_val_patient_overlap": 0,
                "train_val_image_id_and_path_overlap": 0,
                "test_overlap": 0,
            }
        )


def main():
    index, coverage = build_eval_index()
    links = defaultdict(set)
    report = {
        "seed": SEED,
        "evaluation_inputs": coverage,
        "manifests": {},
        "splits": {},
        "limitations": [
            "Exact dataset-scoped image IDs/stems and patient IDs, and global resolved paths. "
            "Cross-dataset subjects, transformed duplicates, and missing identifiers require external linkage.",
            "AbdomenAtlas and TotalSegmentator MRI release case IDs are used as supplied patient keys. "
            "Independent person-level linkage is unavailable for those cases.",
            "Report modality and text-label rules are heuristic. Review candidates in context.",
            "Training inventories and repository fixtures inside eval roots are not treated as holdout manifests.",
        ],
    }
    split_specs = {
        "seg": (0.12, "seg_v12_train", "seg_v12_val"),
        "spatial": (0.10, "spatial_cf_v12_train", "spatial_cf_v12_val"),
        "3d": (0.10, "train_3d_v12", "val_3d_v12"),
    }
    candidates = []
    for kind, path in INPUTS.items():
        counts = Counter()
        examples = defaultdict(list)
        overlap_by_manifest = Counter()
        issues_by_source = defaultdict(Counter)
        missing_patients = Counter()
        excluded = Counter()
        eligible = 0
        for number, row in enumerate(records(path), 1):
            counts["rows"] += 1
            source = infer_source(row, "bhsd" if kind == "bhsd" else "ct_rate" if kind == "delta_3d" else "unknown")
            keys = identity(row, path.parent, source, links)
            if kind in {"2d", "3d"}:
                for field, value in assets(row).items():
                    if field in MEDIA:
                        links[(source, stem(value))].update(keys)
            has_patient = any(key[0] == "patient" for key in keys)
            if not has_patient:
                missing_patients[source] += 1
            issues = defaultdict(list)
            for category, detail in findings(row, kind):
                issues[category].append(detail)
            media = assets(row)
            resolved = {}
            for field, value in media.items():
                absolute, exists = locate(path.parent, value)
                if exists:
                    resolved[field] = absolute
                else:
                    issues["broken_path"].append({field: value})
            for field in sorted(REQUIRED_MEDIA[kind] - media.keys()):
                issues["broken_path"].append({field: "missing image or volume reference"})
            overlap = keys & index.keys()
            if overlap:
                issues["eval_overlap"].extend(sorted(overlap))
                overlap_by_manifest.update(set().union(*(index[key] for key in overlap)))
            for category, details in issues.items():
                counts[category] += 1
                issues_by_source[category][source] += 1
                if category == "eval_overlap" or len(examples[category]) < 30:
                    examples[category].append(
                        {"row": number, "id": row.get("id", row.get("id1")), "source": source, "details": details}
                    )
            if kind not in split_specs:
                continue
            reasons = set(issues) & {"placeholder", "broken_path", "eval_overlap", "contradictory_labels"}
            if not has_patient or (
                kind == "spatial"
                and not all(
                    str(row.get(field) or "").strip().lower() not in PLACEHOLDERS
                    for field in ("patient_id1", "patient_id2")
                )
            ):
                reasons.add("unlinked_patient")
            if reasons:
                excluded.update((source, reason) for reason in reasons)
                continue
            output = row | resolved
            if kind == "seg" and not output.get("patient_id"):
                output["patient_id"] = next(key[2] for key in sorted(keys) if key[0] == "patient")
            stratum = row["axis"] if kind == "spatial" else source
            candidates.append((output, keys, (kind, stratum)))
            eligible += 1
        report["manifests"][kind] = {
            "path": str(path),
            "counts": counts,
            "examples": examples,
            "eval_overlap_by_manifest": overlap_by_manifest,
            "issues_by_source": issues_by_source,
            "missing_patient_identity_by_source": missing_patients,
        }
        logging.info("%s %s", kind, dict(counts))
        if kind in split_specs:
            report["splits"][kind] = {
                "excluded_rows": counts["rows"] - eligible,
                "excluded_by_source_and_reason": {f"{s}/{r}": n for (s, r), n in excluded.items()},
            }
    write_splits(report, candidates, split_specs, index)
    atomic_json(OUT / "audits/manifest_qa_and_splits.json", report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "audits").mkdir(parents=True, exist_ok=True)
    main()
