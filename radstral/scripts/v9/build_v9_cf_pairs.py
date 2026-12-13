#!/usr/bin/env python3
"""Build spatial counterfactual pairs from the audited v7 training manifests."""

import logging
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.v7 import build_v7_2d_and_seg_data as v7

OUTPUT = v7.HOME / "radstral_v9"
CAPS = {"rexgradient": 6, "chestx_det": 10, "siim_pneumothorax": 6}
TARGETS = {"count": 3200, "laterality": 2800, "zone": 2600}

# Explicit noun forms, including plural forms that do not end in a simple -s.
NOUNS = {
    "nodule": ("pulmonary nodule", "pulmonary nodules", r"nodule(s)?"),
    "mass": ("lung mass", "lung masses", r"mass(es)?(?!\s+effect)"),
    "consolidation": ("airspace consolidation", "airspace consolidations", r"consolidation(s)?"),
    "lung_opacity": ("lung opacity", "lung opacities", r"opacit(y|ies)"),
    "fracture": ("fracture", "fractures", r"fracture(s)?"),
    "calcification": ("calcification", "calcifications", r"calcification(s)?"),
    "effusion": ("pleural effusion", "pleural effusions", r"effusion(s)?"),
    "atelectasis": ("focus of atelectasis", "foci of atelectasis", r"atelectasis"),
}
MENTIONS = {name: re.compile(rf"\b{forms[2]}\b") for name, forms in NOUNS.items()}
CLAUSE = re.compile(r"(?<!\d)\.|\.(?!\d)|[;\n]|\b(?:but|however|although)\b")
NEGATED = re.compile(
    r"\b(?:no|not|none|without|neither|nor|negative|absen\w*|resolv\w*|free of|"
    r"clear of|no longer|rather than)\b"
)
UNCERTAIN = re.compile(
    r"\b(?:possible|possibly|potential\w*|probabl\w*|question\w*|suspic\w*|"
    r"suspect\w*|worrisome|may|might|could|cannot|uncertain\w*|suggest\w*|likely|"
    r"versus|vs|or|concern\w*|exclude\w*|indeterminate|equivocal|nonspecific)\b"
)
BLOCK = re.compile(
    r"\b(?:no|not|without|neither|nor|negative|absen\w*|resolv\w*|clear\w*|"
    r"possible|possibly|potential\w*|probabl\w*|question\w*|suspect\w*|"
    r"may|might|could|cannot|uncertain\w*|suggest\w*|likely|versus|vs|or|"
    r"concern\w*|exclude\w*|difficult|indeterminate|equivocal|"
    r"represent\w*|compatible|consistent|consider\w*|"
    r"history|prior|previously|reported|known|evaluate|assess|rule out|"
    r"recommend\w*|correlat\w*|seen on ct|on the ct|nonvisual\w*)\b"
)
SINGULAR = r"a|an|single|solitary|unifocal|isolated|one|focal|unilateral"
MULTIPLE = r"multiple|multifocal|bilateral|bilaterally|scattered|several|numerous|diffus\w*|[2-9]|two|three|four"
MODIFIER = (
    r"new|stable|unchanged|persistent|residual|increas\w*|decreas\w*|"
    r"punctate|nodular|rounded|round|calcified|noncalcified|ovoid|spiculated|"
    r"small|tiny|large|trace|minimal|mild|moderate|dense|patchy|linear|subsegmental|"
    r"old|healed|healing|acute|chronic|displaced|nondisplaced|posterior|anterior|"
    r"pulmonary|lung|airspace|parenchymal|pleural|rib|"
    r"right(?:-sided)?|left(?:-sided)?|upper|lower|middle|lobe|basilar|bibasilar|apical|"
    r"\d+(?:\.\d+)?\s*(?:mm|cm)"
)
SINGLE_PREFIX = re.compile(rf"\b(?:{SINGULAR})(?:[ -]+(?:{MODIFIER})){{0,8}}[ -]+$")
MULTI_PREFIX = re.compile(rf"\b(?:{MULTIPLE})(?:[ -]+(?:{MODIFIER})){{0,8}}[ -]+$")
MULTI_FOCI = re.compile(rf"\b(?:(?:{MULTIPLE})\s+(?:areas|regions|foci)|foci)\s+of\s*$")
SINGLE_FOCUS = re.compile(r"\b(?:a|one|single|solitary|isolated)\s+(?:small\s+)?focus\s+of\s*$")
BILATERAL = re.compile(r"\b(?:bilaterally|in both (?:lungs|lung bases|hemithoraces))\b")
NON_CXR = {
    "effusion": re.compile(r"\b(?:pericardial|joint)\b"),
    "mass": re.compile(r"\b(?:neck|abdomin\w*|renal|hepatic|breast|splenic|pancreatic)\b"),
    "nodule": re.compile(r"\b(?:thyroid|skin|nipple|breast|hepatic)\b"),
}
SIDE = re.compile(r"\b(?:right|left|bilateral\w*|bibasilar|biapical)\b")
ZONES = {
    "upper": re.compile(r"\b(?:upper|apex|apices|apical|biapical)\b"),
    "lower": re.compile(r"\b(?:lower|basilar|bibasilar|base|bases|basal)\b"),
}
LOCATION_ALIASES = {
    **MENTIONS,
    "effusion": re.compile(r"\b(?:effusions?|pleural fluid)\b"),
    "lung_opacity": re.compile(r"\bopacit(?:y|ies)\b"),
    "infiltration": re.compile(r"\binfiltrat\w*\b"),
    **{name: re.compile(rf"\b{name}s?\b") for name in ("fibrosis", "pneumothorax")},
}


def report_clauses(report, positive_sections_only=True):
    # History/indication and comparison text can describe a different exam.
    sections = re.split(
        r"(?im)\b(findings?|impression|conclusion|comparison|"
        r"history|clinical history|indication|technique)\s*:",
        report,
    )
    if len(sections) > 1:
        report = "\n".join(
            body
            for label, body in zip(sections[1::2], sections[2::2], strict=False)
            if not positive_sections_only or label.lower() in {"finding", "findings", "impression", "conclusion"}
        )
    return [" ".join(part.split()) for part in CLAUSE.split(report.lower()) if part.strip()]


def grammar_is_plural(finding, match):
    if finding == "lung_opacity":
        return match[1] == "ies"
    return bool(match.lastindex and match[1])


def count_candidates(clauses, uncertain, report):
    positive_clauses = set(clauses)
    all_clauses = report_clauses(report, positive_sections_only=False)
    for finding, pattern in MENTIONS.items():
        if finding in uncertain:
            continue
        singles, multiples = [], []
        plural_anywhere = False
        unresolved_mentions = []
        for clause in all_clauses:
            for mention in pattern.finditer(clause):
                # Stop modifiers at another finding or punctuation. Match
                # quantities immediately before the noun, not anywhere nearby.
                before = clause[: mention.start()]
                after = re.split(r",|\band\b|\bwith\b", clause[mention.end() :], maxsplit=1)[0]
                plural = (
                    grammar_is_plural(finding, mention)
                    or MULTI_PREFIX.search(before)
                    or MULTI_FOCI.search(before)
                    or BILATERAL.search(after)
                    or re.search(r"\b(?:bibasilar|biapical)\s+$", before)
                )
                plural_anywhere |= bool(plural)
                non_cxr = finding in NON_CXR and NON_CXR[finding].search(clause)
                opacity_artifact = finding == "lung_opacity" and re.search(
                    r"\b(?:external|artifact|overlying soft tissues?|clothing|densities over "
                    r"the abdomen)\b",
                    clause,
                )
                if clause not in positive_clauses or non_cxr or opacity_artifact or NEGATED.search(clause):
                    continue
                unresolved_mentions.append((clause, plural))
                if BLOCK.search(clause) or UNCERTAIN.search(clause):
                    continue
                if plural:
                    if grammar_is_plural(finding, mention) or not re.search(r"\bdiffus\w*\b", before):
                        multiples.append(clause)
                elif SINGLE_FOCUS.search(before) or (
                    SINGLE_PREFIX.search(before)
                    and (finding != "atelectasis" or re.search(r"\b(?:focal|unifocal)\b", before))
                ):
                    singles.append(clause)
        if multiples:
            if finding == "effusion":
                # Singular wording for the same unilateral collection can
                # contradict plural morphology in a separate section.
                combined = " ".join(multiples)
                sides = set(SIDE.findall(combined))
                if (
                    len(sides) == 1
                    and sides <= {"left", "right"}
                    and any(not plural for _, plural in unresolved_mentions)
                ):
                    continue
            yield "count", finding, "multiple", None, multiples[0]
        elif singles and not plural_anywhere:
            # Distinct laterality or zones elsewhere can describe a second
            # focus even when both mentions use a singular noun.
            clean = list(dict.fromkeys(clause for clause, _ in unresolved_mentions))
            if any(UNCERTAIN.search(clause) for clause in clean):
                continue
            sides = set(SIDE.findall(" ".join(clean)))
            zones = {zone for zone, regex in ZONES.items() if any(regex.search(c) for c in clean)}
            if (
                len(sides) <= 1
                and len(zones) <= 1
                and not re.search(r"\b(?:another|additional|second|separate)\b", " ".join(clean))
                and all(len(list(pattern.finditer(c))) == 1 for c in clean)
            ):
                yield "count", finding, "single", None, singles[0]


def report_candidates(row):
    if row.get("view") not in v7.FRONTAL:
        return
    report = row.get("text_long") or ""
    clauses = report_clauses(report)
    uncertain = {label.lower().replace(" ", "_") for label in row.get("uncertain_labels", [])}
    yield from count_candidates(clauses, uncertain, report)
    clean = [
        clause
        for clause in clauses
        if not (BLOCK.search(clause) or NEGATED.search(clause) or UNCERTAIN.search(clause))
    ]
    for axis, finding, value, context in v7.report_candidates(row):
        pattern = LOCATION_ALIASES.get(finding)
        if pattern is None:
            continue
        mentions = [clause for clause in clean if pattern.search(clause)]
        side = value if axis == "laterality" else context
        locations = set(SIDE.findall(" ".join(mentions)))
        if locations != {side}:
            continue
        zone = {"upper_apex": "upper", "lower_base": "lower"}.get(context) if axis == "laterality" else value
        evidence = [
            clause
            for clause in mentions
            if side in SIDE.findall(clause) and (zone is None or ZONES[zone].search(clause))
        ]
        if evidence and (
            not zone or not any(ZONES[other].search(c) for c in mentions for other in ZONES if other != zone)
        ):
            yield axis, finding, value, context, evidence[0]


@dataclass(frozen=True)
class Endpoint:
    id: str
    image: str
    patient: str
    evidence: str


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".dcm", ".nii", ".gz", ".npz", ".npy"}
IDENTITY_KEY = re.compile(
    r"(?:id|image_id|imageid|study_id|studyinstanceuid|seriesinstanceuid|"
    r"sopinstanceuid|patient_id|patientid|subject_id|group)(?:_?[ab12])?$",
    re.I,
)
PATH_KEY = re.compile(
    r"(?:image(?:_path)?|img|volume(?:_path)?|path|filename|file_name|"
    r"imagepath|dicom_path|png_path|source_image_path|filestem|volumename)(?:_?[ab12])?$",
    re.I,
)


def path_keys(value, base):
    path = Path(value)
    return {path.as_posix().lower(), (base / path).resolve().as_posix().lower()}


def stem_key(path):
    name = Path(path).name.lower()
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def metadata_records(data):
    if isinstance(data, dict):
        yield data
        for value in data.values():
            if isinstance(value, (dict, list)):
                yield from metadata_records(value)
    elif isinstance(data, list):
        for value in data:
            yield from metadata_records(value)


def index_record(record, base, index):
    for key, value in record.items():
        if isinstance(value, (str, int)) and value != "" and IDENTITY_KEY.fullmatch(key):
            token = str(value).strip().lower()
            field = "patients" if key.lower().startswith(("patient", "subject")) else "ids"
            index[field].update((token, token.rsplit(":", 1)[-1]))
        elif isinstance(value, str) and value and PATH_KEY.fullmatch(key):
            index["paths"].update(path_keys(value, base))
            index["stems"].add(stem_key(value))
        elif key.lower() in {"images", "imagepath"} and isinstance(value, list):
            for image in value:
                if isinstance(image, str) and image:
                    index["paths"].update(path_keys(image, base))
                    index["stems"].add(stem_key(image))


def supplemental_index():
    roots = (v7.EVAL, v7.SOTA / "external_ood_eval", v7.REPO / "data/heldout_eval_2d")
    mmvp = sorted(
        set((v7.HOME / "radstral_eval_results").rglob("rad_mmvp_300_pairs.json"))
        | set((v7.V6 / "results").rglob("rad_mmvp_300_pairs.json"))
    )
    if not mmvp:
        raise ValueError("Rad-MMVP pair manifests are required")
    indexes, inventory = {}, {}
    keyed_metadata = {
        "nih14_eval_meta.json",
        "vindr_test_boxes.json",
        "chexpert_meta.json",
        "gt_segmentations_val_sample.json",
    }
    for root in (*roots, *mmvp):
        if not root.exists():
            raise FileNotFoundError(root)
        index = {field: set() for field in ("ids", "patients", "paths", "stems")}
        manifests = {}
        image_files = 0
        if root in mmvp:
            records = json.loads(root.read_text())
            if len(records) != 300 or any(not row.get("img1") or not row.get("img2") for row in records):
                raise ValueError(f"Incomplete Rad-MMVP manifest: {root}")
            for row in records:
                index_record(row, root.parent, index)
            manifests[str(root)] = len(records)
        else:
            for path in sorted(root.rglob("*")):
                if not path.is_file() or ".git" in path.parts:
                    continue
                if path.suffix.lower() == ".jsonl":
                    n = 0
                    for row in v7.rows(path):
                        n += 1
                        for record in metadata_records(row):
                            index_record(record, path.parent, index)
                    manifests[str(path)] = n
                elif path.suffix.lower() in {".json", ".csv", ".tsv"}:
                    if path.suffix.lower() == ".json":
                        data = json.loads(path.read_text(encoding="utf-8-sig"))
                        if path.name in keyed_metadata:
                            for key in data:
                                if Path(key).suffix.lower() in IMAGE_SUFFIXES:
                                    index_record({"path": key}, path.parent, index)
                                else:
                                    index_record({"id": key}, path.parent, index)
                        records = list(metadata_records(data))
                    else:
                        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
                        with path.open(encoding="utf-8-sig", newline="") as stream:
                            records = list(csv.DictReader(stream, delimiter=delimiter))
                    for record in records:
                        index_record(record, path.parent, index)
                    manifests[str(path)] = len(records)
                elif path.suffix.lower() in IMAGE_SUFFIXES:
                    index["paths"].update(path_keys(str(path), root))
                    index["stems"].add(stem_key(path))
                    image_files += 1
        for identity in index["ids"] | index["stems"]:
            if match := re.fullmatch(r"(\d{8})_\d{3}", identity):
                index["patients"].add(str(int(match[1])))
        index["aliases"] = index["ids"] | index["stems"]
        indexes[str(root)] = index
        inventory[str(root)] = {
            "manifest_rows": manifests,
            "image_files": image_files,
            **{field: len(values) for field, values in index.items()},
        }
    return indexes, inventory


def load_candidates(evaluation, indexes):
    ids, patients, hashes, dhashes, provenance, chest_map, chest_train, instances, siim_alias, _ = evaluation
    pools = defaultdict(lambda: defaultdict(list))
    exclusions = defaultdict(Counter)
    scanned = Counter()
    accepted = {}
    rex_paths = {}
    snapshot = v7.SOTA / ".cache/datasets--rajpurkarlab--ReXGradient-160K/snapshots"
    metadata = sorted(snapshot.glob("*/metadata/train_metadata_view_position.json"))
    if not metadata:
        raise FileNotFoundError("Missing original ReXGradient training image metadata")
    for path in metadata:
        for record in json.loads(path.read_text()).values():
            rex_paths.setdefault(record["StudyInstanceUid"], set()).update(record["ImagePath"])

    def overlaps(row, image):
        row_ids, row_patients = v7.identities(row, chest_map)
        row_stems = {stem_key(image), stem_key(image.resolve())}
        folder = v7.MASKS if row["source"] != "rexgradient" else v7.DATA
        row_paths = path_keys(row["image"], v7.OUT / folder) | path_keys(str(image), v7.OUT)
        if row["source"] == "rexgradient":
            originals = rex_paths.get(row["study_id"])
            if not originals:
                raise ValueError(f"No original ReXGradient image path for {row['id']}")
            row_stems.update(stem_key(path) for path in originals)
            row_paths.update(path.lower() for path in originals)
        matches = {}
        inherited = {
            "id": bool(row_ids & ids),
            "image_stem": bool(row_stems & ids),
            "patient_id": bool(row_patients & patients),
            "fingerprint": bool(provenance.get(row["id"], set()) & hashes),
        }
        if any(inherited.values()):
            matches["v7_eval_index"] = [field for field, hit in inherited.items() if hit]
        for name, index in indexes.items():
            hits = {
                "id": row_ids & (index["aliases"]),
                "patient_id": row_patients & index["patients"],
                "image_stem": row_stems & index["aliases"],
                "image_path": row_paths & index["paths"],
            }
            if fields := [field for field, hit in hits.items() if hit]:
                matches[name] = fields
        return matches

    for folder, filename, sources in (
        (v7.DATA, "train_v7.jsonl", {"rexgradient", "nih14"}),
        (v7.MASKS, "seg_v7_train.jsonl", {"chestx_det", "siim_pneumothorax"}),
    ):
        for row in v7.rows(v7.OUT / folder / filename):
            source = row["source"]
            if source not in sources:
                continue
            scanned[source] += 1
            if source == "nih14":
                exclusions[source]["label_derived_caption"] += 1
                continue
            rel = folder / row["image"]
            image = v7.OUT / rel
            if folder == v7.MASKS:
                if source == "chestx_det" and image.stem not in chest_train:
                    raise ValueError(f"Unknown ChestX-Det train ID: {image.stem}")
                if source == "siim_pneumothorax" and image.stem not in siim_alias:
                    raise ValueError(f"Unknown SIIM train ID: {image.stem}")
                candidates = [
                    (
                        axis,
                        finding,
                        value,
                        context,
                        f"mask and {instances.get(image.stem, {}).get(finding, 0)} deduplicated annotation boxes",
                    )
                    for axis, finding, value, context in v7.mask_candidates(row, instances.get(image.stem, {}))
                ]
            else:
                candidates = list(report_candidates(row))
            if not candidates:
                exclusions[source]["no_eligible_evidence"] += 1
                continue
            patient = str(row.get("patient_id") or "").strip().lower()
            if not patient:
                exclusions[source]["missing_patient_id"] += 1
                continue
            if rel.is_absolute() or ".." in rel.parts or not image.is_file():
                raise ValueError(f"Invalid training image: {image}")
            matches = overlaps(row, image)
            if matches:
                exclusions[source].update(f"{name}:{field}" for name, fields in matches.items() for field in fields)
                continue
            if folder == v7.MASKS or not provenance.get(row["id"]):
                with v7.Image.open(image) as pixels:
                    if v7.fingerprint(pixels) in hashes or (folder == v7.MASKS and v7.legacy_dhash(pixels) in dhashes):
                        exclusions[source]["eval_pixel_fingerprint"] += 1
                        continue
            accepted[rel.as_posix()] = row
            for axis, finding, value, context, evidence in candidates:
                endpoint = Endpoint(row["id"], rel.as_posix(), patient, evidence)
                pools[axis, source, finding, context][value].append(endpoint)
    return pools, accepted, overlaps, scanned, exclusions


def caption(axis, finding, value, variant):
    if axis == "count":
        singular, plural, _ = NOUNS[finding]
        phrase = f"a single {singular}" if value == "single" else f"multiple {plural}"
        return (
            f"Chest radiograph shows {phrase}.",
            f"There is {phrase}." if value == "single" else f"There are {phrase}.",
            f"{phrase.removeprefix('a ').capitalize()} {'is' if value == 'single' else 'are'} visible.",
            f"{phrase.removeprefix('a ').capitalize()} "
            f"{'is' if value == 'single' else 'are'} seen on this radiograph.",
        )[variant]
    name = {
        "effusion": "pleural effusion",
        "lung_opacity": "lung opacity",
        "mass": "lung mass",
        "nodule": "pulmonary nodule",
        "pleural_thickening": "pleural thickening",
    }.get(finding, finding.replace("_", " "))
    if axis == "zone":
        location = f"over the {value} lung zone"
    else:
        anatomy = "hemithorax" if finding in {"effusion", "pneumothorax", "pleural_thickening"} else "lung"
        location = f"in the {value} {anatomy}"
    return (
        f"{name.capitalize()} {location}.",
        f"Chest radiograph shows {name} {location}.",
        f"{name.capitalize()} is seen {location}.",
        f"There is {name} {location}.",
    )[variant]


def pick_pairs(pools, seed=2029):
    rng = random.Random(seed)
    use = Counter()
    seen = set()
    results = []
    count_samples = []
    for axis, target in TARGETS.items():
        values = v7.AXES[axis]
        groups = []
        for (kind, source, finding, _context), candidates in pools.items():
            if kind != axis or not all(candidates.get(value) for value in values):
                continue
            sides = [list(dict.fromkeys(candidates[value])) for value in values]
            for side in sides:
                rng.shuffle(side)
            groups.append((source, finding, sides))
        rng.shuffle(groups)
        selected = Counter()
        for limit in range(1, max(CAPS.values()) + 1):
            # Increase allowed reuse only after exhausting the lower-use round.
            active = list(groups)
            cursors = defaultdict(list)
            for source, _finding, sides in groups:
                group_limit = min(limit, CAPS[source])
                cursors[id(sides)] = [
                    sorted((ep for ep in side if use[ep.image] < group_limit), key=lambda ep: use[ep.image])
                    for side in sides
                ]
            while active and sum(selected.values()) < target:
                next_round = []
                for source, finding, sides in active:
                    if sum(selected.values()) >= target:
                        break
                    if axis == "count" and source == "chestx_det" and selected[source] >= 200:
                        continue
                    group_limit = min(limit, CAPS[source])
                    first, second = cursors[id(sides)]
                    first[:] = [ep for ep in first if use[ep.image] < group_limit]
                    second[:] = [ep for ep in second if use[ep.image] < group_limit]
                    pair = next(
                        (
                            (a, b)
                            for a in first
                            for b in second
                            if a.patient != b.patient
                            and a.image != b.image
                            and frozenset((a.image, b.image)) not in seen
                        ),
                        None,
                    )
                    if pair is None:
                        continue
                    a, b = pair
                    seen.add(frozenset((a.image, b.image)))
                    use.update((a.image, b.image))
                    variant = rng.randrange(4)
                    # Balance which value occupies the first position.
                    order = (1, 0) if rng.getrandbits(1) else (0, 1)
                    row = {
                        "axis": axis,
                        "finding": finding,
                        "source": source,
                        "values": [values[index] for index in order],
                    }
                    sample = {"finding": finding, "source": source, "endpoints": []}
                    for i, index in enumerate(order, 1):
                        endpoint, value = pair[index], values[index]
                        prompt = caption(axis, finding, value, variant)
                        row.update(
                            {
                                f"id{i}": endpoint.id,
                                f"img{i}": endpoint.image,
                                f"text{i}": prompt,
                                f"patient_id{i}": endpoint.patient,
                            }
                        )
                        sample["endpoints"].append(
                            {"id": endpoint.id, "text": prompt, "value": value, "evidence": endpoint.evidence}
                        )
                    results.append(row)
                    if axis == "count" and source == "rexgradient":
                        count_samples.append(sample)
                    selected[source] += 1
                    next_round.append((source, finding, sides))
                active = next_round
            if sum(selected.values()) >= target:
                break
    rng.shuffle(results)
    return results, random.Random(seed + 1).sample(count_samples, 15)


def verify(pairs, accepted, overlaps, eval_names):
    pair_counts = defaultdict(Counter)
    unique = defaultdict(lambda: defaultdict(set))
    finding_counts = defaultdict(Counter)
    use = defaultdict(Counter)
    checked = set()
    final_hits = {
        name: dict.fromkeys(("id", "patient_id", "image_stem", "image_path", "fingerprint"), 0)
        for name in ("v7_eval_index", *eval_names)
    }
    for pair in pairs:
        axis, source = pair["axis"], pair["source"]
        if pair["patient_id1"] == pair["patient_id2"]:
            raise ValueError(f"Same-patient pair: {pair}")
        pair_counts[axis][source] += 1
        finding_counts[axis][pair["finding"]] += 1
        for i in (1, 2):
            rel = pair[f"img{i}"]
            row = accepted[rel]
            image = v7.OUT / rel
            if not image.is_file() or row["id"] != pair[f"id{i}"] or row["source"] != source:
                raise ValueError(f"Invalid endpoint: {rel}")
            unique[axis][source].add(rel)
            use[source][rel] += 1
            if rel in checked:
                continue
            checked.add(rel)
            for name, fields in overlaps(row, image).items():
                for field in fields:
                    final_hits[name][field] += 1
    max_use = {source: max(counts.values()) for source, counts in use.items()}
    if any(maximum > CAPS[source] for source, maximum in max_use.items()):
        raise ValueError(f"Exceeded reuse cap: {max_use}")
    if any(count for fields in final_hits.values() for count in fields.values()):
        raise ValueError(f"Final endpoint leakage: {final_hits}")
    count_unique = {axis: sum(map(len, sources.values())) for axis, sources in unique.items()}
    if count_unique["count"] < 1500:
        raise ValueError(f"Count diversity below target: {count_unique['count']}")
    return {
        "pairs_per_axis_source": pair_counts,
        "pairs_per_axis_finding": finding_counts,
        "unique_images_per_axis": count_unique,
        "unique_images_per_axis_source": {
            axis: {source: len(images) for source, images in sources.items()} for axis, sources in unique.items()
        },
        "global_max_image_reuse": max_use,
        "unique_endpoints_checked": len(checked),
        "endpoint_occurrences_checked": 2 * len(pairs),
        "missing_endpoint_paths": 0,
        "final_unique_endpoint_matches": final_hits,
    }


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    logging.info("%s", "Indexing held-out datasets and Rad-MMVP")
    indexes, inventory = supplemental_index()
    evaluation = v7.evaluation_index()
    logging.info("%s", "Mining training reports and masks")
    pools, accepted, overlaps, scanned, exclusions = load_candidates(evaluation, indexes)
    logging.info("%s", "Pairing eligible endpoints")
    pairs, sample = pick_pairs(pools)
    audit = verify(pairs, accepted, overlaps, indexes)
    audit.update(
        {
            "targets": TARGETS,
            "reuse_caps": CAPS,
            "training_rows_scanned": scanned,
            "training_exclusions": exclusions,
            "evaluation_inventory": inventory,
            "inherited_evaluation_index": evaluation[-1],
            "candidate_groups": [
                {
                    "axis": axis,
                    "source": source,
                    "finding": finding,
                    "context": context,
                    "counts": {value: len(items) for value, items in values.items()},
                }
                for (axis, source, finding, context), values in sorted(
                    pools.items(), key=lambda item: tuple(str(field) for field in item[0])
                )
            ],
            "random_rexgradient_count_review_sample": sample,
        }
    )

    def write_pairs(stream):
        for row in pairs:
            v7.write_row(stream, row)

    write_atomic(OUTPUT / "data/spatial_cf_pairs_v9.jsonl", write_pairs)
    write_atomic(OUTPUT / "audit_v9_cf_pairs.json", lambda stream: json.dump(audit, stream, indent=2))
    logging.info("%s", json.dumps({key: value for key, value in audit.items() if key != "candidate_groups"}, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
