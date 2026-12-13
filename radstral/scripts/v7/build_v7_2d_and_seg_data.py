#!/usr/bin/env python3
"""Build and audit the Radstral v7 2D and spatial training manifests."""

import logging
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import random
import re
from collections import Counter, defaultdict, deque
from hashlib import md5, sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import imagehash
import pyarrow.parquet as pq
from PIL import Image, ImageOps

HOME = Path.home()
REPO = Path(__file__).resolve().parents[2]
SOTA = HOME / "radstral_sota_data"
EVAL = HOME / "radstral_eval_data"
V6 = HOME / "radstral_v6"
OUT = HOME / "radstral_v7"
DATA = Path("data/sota_2d")
MASKS = Path("masks")
POOL = REPO / "data/fracatlas.jsonl"
FRONTAL = {"AP", "PA", "POSTERO_ANTERIOR", "ANTERO_POSTERIOR"}
LONG_SOURCES = {"rexgradient", "rocov2", "pmc_oa"}
AXES = {"laterality": ("right", "left"), "zone": ("upper", "lower"), "count": ("single", "multiple")}
CXR_FINDINGS = {
    "atelectasis": "niedodma",
    "calcification": "zwapnienie",
    "cardiomegaly": "kardiomegalia",
    "consolidation": "konsolidacja",
    "diffuse_nodule": "rozsiane guzki płucne",
    "effusion": "płyn w jamie opłucnej",
    "emphysema": "rozedma",
    "fibrosis": "włóknienie",
    "fracture": "złamanie",
    "mass": "masa płucna",
    "nodule": "guzek płucny",
    "pleural_thickening": "pogrubienie opłucnej",
    "pneumothorax": "odma opłucnowa",
    "lung_opacity": "zacienienie płucne",
    "infiltration": "naciek",
}
EN_FINDINGS = {
    "effusion": "pleural effusion",
    "diffuse_nodule": "diffuse pulmonary nodules",
    "fracture": "rib or bone fracture",
}
FOCAL_FINDINGS = {"calcification", "consolidation", "mass", "nodule", "fracture"}
LUNG_FINDINGS = {
    "atelectasis",
    "consolidation",
    "effusion",
    "fibrosis",
    "mass",
    "nodule",
    "pneumothorax",
    "lung_opacity",
    "infiltration",
}
PL_FINDINGS = {
    **CXR_FINDINGS,
    "lung_parenchyma": "miąższ płucny",
    "brain_tumor": "guz mózgu",
    "intracranial_hemorrhage": "krwawienie śródczaszkowe",
    "gastrointestinal_polyp": "polip przewodu pokarmowego",
    "kidney": "nerka",
    "kidney_tumor": "guz nerki",
    "kidney_cyst": "torbiel nerki",
    "spleen": "śledziona",
    "right_kidney": "prawa nerka",
    "left_kidney": "lewa nerka",
    "gallbladder": "pęcherzyk żółciowy",
    "esophagus": "przełyk",
    "liver": "wątroba",
    "stomach": "żołądek",
    "aorta": "aorta",
    "inferior_vena_cava": "żyła główna dolna",
    "pancreas": "trzustka",
    "right_adrenal": "prawe nadnercze",
    "left_adrenal": "lewe nadnercze",
    "duodenum": "dwunastnica",
    "urinary_bladder": "pęcherz moczowy",
    "prostate": "gruczoł krokowy",
    "uterus": "macica",
    "prostate_uterus": "gruczoł krokowy lub macica",
}


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def parquet_rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        yield from batch.to_pylist()


def image_paths(row):
    for key, value in row.items():
        if isinstance(value, str) and (
            key in {"image", "image_path", "volume_path"} or re.fullmatch(r"image(?:_path)?_[ab12]", key)
        ):
            yield value
        elif key == "images" and isinstance(value, list):
            yield from (path for path in value if isinstance(path, str))


def identities(row, chest_to_nih):
    ids, patients = set(), set()
    for key, value in row.items():
        if value is None or value == "":
            continue
        if re.fullmatch(r"(?:id|image_id|study_id|group)(?:_[ab12])?", key):
            ids.add(str(value).strip().lower())
        elif re.fullmatch(r"patient_id(?:_[ab12])?", key):
            patients.add(str(value).strip().lower())
    paths = [path.lower() for path in image_paths(row)]
    ids.update(
        Path(path).name.removesuffix(".nii.gz").rsplit(".", 1)[0]
        if not path.endswith(".nii.gz")
        else Path(path).name[:-7]
        for path in paths
    )
    for value in tuple(ids):
        if ":" in value:
            ids.add(value.rsplit(":", 1)[-1])
    is_chest = row.get("source") == "chestx_det" or any("/chestx_det/" in p for p in paths)
    is_siim = row.get("source") == "siim_pneumothorax"
    for value in tuple(ids):
        if is_chest and (match := re.fullmatch(r"(?:chestx_det_|train_|test_)?(\d+)", value)):
            raw = match[1]
            ids.add(raw)
            if raw in chest_to_nih:
                ids.add(chest_to_nih[raw])
        if is_siim and re.fullmatch(r"[a-f0-9]{12}", value):
            ids.add(f"siim_{value}")
    for value in ids:
        if match := re.fullmatch(r"(\d{8})_\d{3}", value):
            patients.add(str(int(match[1])))
        elif (match := re.match(r"(amos_\d+)_z\d+$", value)) or (match := re.fullmatch(r"(mcucxr_\d+)_\d+", value)):
            patients.add(match[1])
        elif match := re.fullmatch(r"(\d+)_\d+_\d+_wri-.+", value):
            patients.add(str(int(match[1])))
    return ids, patients


def fingerprint(image):
    return str(imagehash.phash(image)), str(imagehash.dhash(image))


def recorded_fingerprints(row):
    for prefix in ("", "source_"):
        if row.get(prefix + "phash") and row.get(prefix + "dhash"):
            yield row[prefix + "phash"], row[prefix + "dhash"]


def legacy_dhash(image):
    pixels = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR).tobytes()
    return int("".join(str(int(pixels[i] > pixels[i - 1])) for i in range(72) if i % 9), 2)


def evaluation_index():
    cache = SOTA / ".cache"
    mapping = json.loads((cache / "chestx-det-nih-train-map.json").read_text())
    chest_to_nih = {key.removeprefix("train_"): value for key, value in mapping.items()}
    snapshot = sorted((cache / "datasets--MedOtter--ChestX-Det/snapshots").iterdir())[0] / "data"
    chest_test = sorted(snapshot.glob("test-*.parquet"))
    chest_train = sorted(snapshot.glob("train-*.parquet"))
    chest_test_ids, chest_train_ids, chest_hashes = set(), set(), set()
    eval_hashes, eval_dhashes = set(), set()
    for path in chest_test:
        for row in parquet_rows(path, ["image_id", "image"]):
            chest_test_ids.add(str(row["image_id"]))
            with Image.open(BytesIO(row["image"]["bytes"])) as image:
                chest_hashes.add(fingerprint(ImageOps.exif_transpose(image).convert("RGB")))
                eval_dhashes.add(legacy_dhash(image))
    if len(chest_test_ids) != 553:
        raise ValueError(f"Expected 553 ChestX-Det test IDs, found {len(chest_test_ids)}")
    chest_instances = {}
    for path in chest_train:
        for row in parquet_rows(path, ["image_id", "annotation_json", "width", "height"]):
            image_id = str(row["image_id"])
            chest_train_ids.add(image_id)
            counts = defaultdict(list)
            annotations = json.loads(row["annotation_json"])
            for name, (x0, y0, x1, y1) in zip(annotations["syms"], annotations["boxes"], strict=True):
                concept = name.lower().replace(" ", "_")
                center = ((x0 + x1) / (2 * row["width"]), (y0 + y1) / (2 * row["height"]))
                if all((center[0] - x) ** 2 + (center[1] - y) ** 2 >= 0.10**2 for x, y in counts[concept]):
                    counts[concept].append(center)
            chest_instances[image_id] = {concept: len(centers) for concept, centers in counts.items()}
    eval_hashes.update(chest_hashes)

    siim = V6 / MASKS / "raw/open_multimodal/siim_pneumothorax"
    siim_train = set()
    siim_test = set()
    for path in sorted(siim.rglob("*.parquet")):
        target = siim_train if path.name.startswith("train-") else siim_test
        target.update(str(row["image_id"]) for row in parquet_rows(path, ["image_id"]))
    if not siim_train or not siim_test:
        raise ValueError("Missing SIIM train or held-out parquet IDs")
    siim_alias = {md5(value.encode()).hexdigest()[:12]: value for value in siim_train}

    required = [
        SOTA / "external_ood_eval" / f"{source}.jsonl"
        for source in ("vindr_cxr", "chexpert", "iu_xray", "padchest_gr", "lidc_idri")
    ]
    required += [EVAL / source / "eval.jsonl" for source in ("grazpedwri_dx", "montgomery")]
    required += [V6 / MASKS / "seg_v6_loc_dev.jsonl"]
    heldout = sorted((REPO / "data/heldout_eval_2d").rglob("*.jsonl"))
    if not heldout:
        raise ValueError("No repo held-out 2D manifests")
    manifests = set(required + heldout)
    manifests.update((V6 / DATA).glob("eval_*.jsonl"))
    manifests.update((REPO / "data").glob("*/eval*.jsonl"))
    manifests.update(EVAL.glob("*/eval.jsonl"))
    manifests.update((SOTA / "sota_3d").glob("eval*.jsonl"))
    manifests.update((SOTA / "external_ood_eval_ext").rglob("eval.jsonl"))
    manifests.add(EVAL / "fracatlas/test_image_only.jsonl")
    ids, patients = set(chest_test_ids) | siim_test, set()
    ids.update("siim_" + md5(value.encode()).hexdigest()[:12] for value in siim_test)
    sizes, scanned, missing = {}, set(), set()
    for path in sorted(manifests):
        n = 0
        for row in rows(path):
            n += 1
            row_ids, row_patients = identities(row, chest_to_nih)
            ids.update(row_ids)
            patients.update(row_patients)
            eval_hashes.update(recorded_fingerprints(row))
            for value in image_paths(row):
                image_path = path.parent / value
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    continue
                image_path = image_path.resolve()
                if image_path in scanned or image_path in missing:
                    continue
                if not image_path.is_file():
                    missing.add(image_path)
                    continue
                scanned.add(image_path)
                with Image.open(image_path) as image:
                    eval_hashes.add(fingerprint(image))
                    if path.parent == V6 / DATA or path in heldout or path in required:
                        eval_dhashes.add(legacy_dhash(image))
        if not n:
            raise ValueError(f"Empty evaluation manifest: {path}")
        sizes[str(path)] = n
    rex_metadata = cache.glob("datasets--rajpurkarlab--ReXGradient-160K/snapshots/*/metadata")
    for folder in sorted(rex_metadata):
        for split in ("valid", "test"):
            path = folder / f"{split}_metadata_view_position.json"
            if not path.is_file():
                continue
            studies = json.loads(path.read_text(encoding="utf-8"))
            sizes[str(path)] = len(studies)
            for record in studies.values():
                patients.add(record["PatientID"].lower())
                ids.add(record["StudyInstanceUid"].lower())
                study_key = f"{record['PatientID']}/{record['StudyInstanceUid']}"
                ids.add(sha256(study_key.encode()).hexdigest()[:32])
                ids.update(Path(path).stem.lower() for path in record["ImagePath"])
    for path in chest_test:
        sizes[str(path)] = pq.ParquetFile(path).metadata.num_rows

    provenance = {}
    recovered_nih = set()
    chest_hash_index = defaultdict(set)
    for phash, dhash in chest_hashes:
        phash, dhash = int(phash, 16), int(dhash, 16)
        for block in range(4):
            chest_hash_index[block, (phash >> (16 * block)) & 0xFFFF].add((phash, dhash))

    def resembles_chest_test(hashes):
        for phash, dhash in hashes:
            phash, dhash = int(phash, 16), int(dhash, 16)
            for block in range(4):
                if any(
                    (phash ^ p).bit_count() <= 3 and (dhash ^ d).bit_count() <= 5
                    for p, d in chest_hash_index[block, (phash >> (16 * block)) & 0xFFFF]
                ):
                    return True
        return False

    for row in rows(V6 / DATA / "train_provenance.jsonl"):
        hashes = set(recorded_fingerprints(row))
        provenance[row["id"]] = hashes
        if row["id"].startswith("nih14:") and resembles_chest_test(hashes):
            raw = row["id"].split(":")[1]
            recovered_nih.add(raw)
            ids.add(raw)
            patients.add(str(int(raw.split("_")[0])))
    audit = {
        "evaluation_manifests": sizes,
        "blocked_image_aliases": len(ids),
        "blocked_patient_ids": len(patients),
        "unique_eval_image_fingerprints": len(eval_hashes),
        "eval_images_fingerprinted": len(scanned),
        "unavailable_eval_image_paths": len(missing),
        "unavailable_eval_image_examples": sorted(map(str, missing))[:8],
        "chestx_det_test_ids": len(chest_test_ids),
        "chestx_det_test_matching_nih_train_provenance": len(recovered_nih),
        "siim_heldout_ids": len(siim_test),
    }
    return (
        ids,
        patients,
        eval_hashes,
        eval_dhashes,
        provenance,
        chest_to_nih,
        chest_train_ids,
        chest_instances,
        siim_alias,
        audit,
    )


REGIONS = {
    "hand": ("hand radiograph", "RTG ręki", "radiografía de la mano"),
    "leg": ("leg radiograph", "RTG nogi", "radiografía de la pierna"),
    "hip": ("hip radiograph", "RTG biodra", "radiografía de la cadera"),
    "shoulder": ("shoulder radiograph", "RTG barku", "radiografía del hombro"),
    "wrist": ("pediatric wrist radiograph", "RTG nadgarstka dziecka", "radiografía pediátrica de muñeca"),
    "unknown": ("musculoskeletal radiograph", "RTG układu kostnego", "radiografía musculoesquelética"),
}
MSK_FIELDS = ("text_short", "text_paraphrase", "text_pl", "text_es", "short_localized_en")


def fracatlas_regions():
    regions = defaultdict(set)
    if POOL.is_file():
        for row in rows(POOL):
            if row["split"] == "train" and row["family"] == "modality_region" and len(row["images"]) == 1:
                regions[Path(row["images"][0]).stem].add(row["options"][row["answer"]].lower())
    return {key: next(iter(values)) for key, values in regions.items() if len(values) == 1}


def improve_msk(row, regions, rng):
    pos = any(str(label).strip().lower() == "fracture" for label in row["pos_labels"])
    neg = any(str(label).strip().lower() == "fracture" for label in row["neg_labels"])
    if pos == neg:
        raise ValueError(f"Missing or conflicting MSK fracture label: {row['id']}")
    row.update(
        known_ontology="msk_fracture", pos_labels=["Fracture"] if pos else [], neg_labels=["Fracture"] if neg else []
    )
    region = "wrist" if row["source"] == "grazpedwri" else regions.get(row["id"].split(":")[-1], "unknown")
    en, pl, es = REGIONS.get(region, REGIONS["unknown"])
    if pos:
        english = [
            f"Fracture visible on the {en}.",
            f"The {en} shows a fracture.",
            f"There is radiographic evidence of fracture on the {en}.",
            f"A fracture is seen on this {en}.",
            f"{en.capitalize()} demonstrating a fracture.",
            f"Findings on this {en} are consistent with a fracture.",
        ]
        polish = [
            f"W badaniu {pl} widoczne jest złamanie.",
            f"{pl} wykazuje cechy złamania.",
            f"Stwierdza się złamanie w badaniu {pl}.",
        ]
        spanish = [
            f"Se observa una fractura en la {es}.",
            f"La {es} muestra una fractura.",
            f"Hay evidencia de fractura en la {es}.",
        ]
    else:
        english = [
            f"No fracture is visible on the {en}.",
            f"The {en} shows no evidence of fracture.",
            f"No radiographic signs of fracture on this {en}.",
            f"No fracture is identified on the {en}.",
            f"{en.capitalize()} without a visible fracture.",
            f"There is no radiographic evidence of fracture on the {en}.",
        ]
        polish = [
            f"W badaniu {pl} nie widać złamania.",
            f"{pl} bez cech złamania.",
            f"Nie stwierdza się złamania w badaniu {pl}.",
        ]
        spanish = [
            f"No se observa fractura en la {es}.",
            f"La {es} no muestra signos de fractura.",
            f"{es.capitalize()} sin evidencia de fractura.",
        ]
    row["text_short"], row["text_paraphrase"], row["short_localized_en"] = rng.sample(english, 3)
    row["text_pl"], row["text_es"] = rng.choice(polish), rng.choice(spanish)


def sub_captions(text):
    text = re.sub(r"(?i)\b(?:findings|impression|conclusion)\s*:\s*", "\n", text or "")
    text = re.sub(r"(?i)\b(fig|dr|cm|mm|vs|approx|no)\.(?=\s+\S)", lambda match: match[1] + "\u2024", text)
    chunks = re.split(r"(?<=[.!?;])\s+|\n+", text)
    captions = {}
    for chunk in chunks:
        chunk = " ".join(chunk.replace("\u2024", ".").split()).strip(" -;")
        if len(re.findall(r"\b[a-zA-Z]+\b", chunk)) >= 2:
            sentence = chunk if chunk.endswith((".", "!", "?")) else chunk + "."
            captions.setdefault(sentence.casefold(), sentence)
    return list(captions.values())[:4]


def spatial(mask):
    weights = dict(mask)
    if not weights or len(weights) != len(mask) or any(not 0 <= i < 400 or not 1 <= value <= 255 for i, value in mask):
        raise ValueError(f"Invalid sparse mask: {mask}")
    total = sum(weights.values())
    right = sum(v for i, v in mask if i % 20 < 9)
    left = sum(v for i, v in mask if i % 20 >= 11)
    # Pixel centers, with at least 15% of area-weighted mask mass on each side.
    laterality = (
        "right"
        if right == total
        else "left"
        if left == total
        else "bilateral"
        if min(left, right) >= 0.15 * total
        else "central"
    )
    y = sum((i // 20 + 0.5) * v for i, v in mask) / (20 * total)
    zone = "upper" if y < 0.42 else "lower" if y > 0.60 else "mid"

    remaining = set(weights)
    components = []
    while remaining:
        component = {remaining.pop()}
        pending = list(component)
        while pending:
            row, col = divmod(pending.pop(), 20)
            for yy in range(max(0, row - 1), min(20, row + 2)):
                for xx in range(max(0, col - 1), min(20, col + 2)):
                    index = yy * 20 + xx
                    if index in remaining:
                        remaining.remove(index)
                        component.add(index)
                        pending.append(index)
        components.append(component)
    return laterality, zone, components


def spatial_prompt(concept, side, zone, anatomical):
    en = EN_FINDINGS.get(concept, concept.replace("_", " ")).capitalize()
    pl = PL_FINDINGS[concept].capitalize()
    if anatomical:
        en_side = {"right": "on the right", "left": "on the left", "bilateral": "bilaterally", "central": "centrally"}
        pl_side = {
            "right": "po stronie prawej",
            "left": "po stronie lewej",
            "bilateral": "obustronnie",
            "central": "centralnie",
        }
    else:
        # Without orientation metadata, refer to the displayed image.
        en_side = {
            "right": "on the image left",
            "left": "on the image right",
            "bilateral": "on both sides of the image",
            "central": "centrally",
        }
        pl_side = {
            "right": "po lewej stronie obrazu",
            "left": "po prawej stronie obrazu",
            "bilateral": "po obu stronach obrazu",
            "central": "centralnie",
        }
    pl_zone = {"upper": "górnej", "mid": "środkowej", "lower": "dolnej"}
    return (
        f"{en} {en_side[side]}, in the {zone} image region.",
        f"{pl} {pl_side[side]}, w {pl_zone[zone]} części obrazu.",
    )


def seg_metadata(row):
    metadata = {}
    for concept, mask in row["pos_masks"].items():
        side, zone, components = spatial(mask)
        cxr = row["modality"] == "cxr"
        en, pl = spatial_prompt(concept, side, zone, cxr)
        flipped_side = {"right": "left", "left": "right"}.get(side)
        flipped_zone = {"upper": "lower", "lower": "upper"}.get(zone)
        hard_neg = None
        if flipped_side:
            hard_neg = spatial_prompt(concept, flipped_side, zone, cxr)[0]
        # Centroid metadata alone cannot rule out a finding in the opposite zone.
        elif flipped_zone and (
            all((index // 20 + 0.5) / 20 >= 0.42 for index, _ in mask)
            and zone == "lower"
            or all((index // 20 + 0.5) / 20 <= 0.60 for index, _ in mask)
            and zone == "upper"
        ):
            hard_neg = spatial_prompt(concept, side, flipped_zone, cxr)[0]
        metadata[concept] = {
            "laterality": side,
            "zone": zone,
            "n_components": len(components),
            "count_bucket": "single" if len(components) == 1 else "multiple",
            "prompt_loc_en": en,
            "prompt_loc_pl": pl,
            "hard_neg_loc_en": hard_neg,
        }
    return metadata


def mask_candidates(row, instance_counts):
    source = row["source"]
    if source not in {"chestx_det", "siim_pneumothorax"}:
        return
    for concept, mask in row["pos_masks"].items():
        side, zone, components = spatial(mask)
        if concept in LUNG_FINDINGS:
            if side in AXES["laterality"]:
                yield "laterality", concept, side, zone
            ys = [(i // 20 + 0.5) / 20 for i, _ in mask]
            if zone == "upper" and max(ys) < 0.42 or zone == "lower" and min(ys) > 0.62:
                yield "zone", concept, zone, side
        if concept in FOCAL_FINDINGS and instance_counts.get(concept) == len(components):
            weights = dict(mask)
            # Tiny islands and thin fragmentation cannot certify distinct lesions.
            if any(len(part) < 2 or sum(weights[i] for i in part) < 255 for part in components):
                continue
            if len(components) == 1 and len(mask) <= 64:
                yield "count", concept, "single", None
            elif len(components) >= 2:
                centers = [
                    (sum(i % 20 for i in part) / len(part), sum(i // 20 for i in part) / len(part))
                    for part in components
                ]
                if all((ax - bx) ** 2 + (ay - by) ** 2 >= 16 for (ax, ay), (bx, by) in combinations(centers, 2)):
                    yield "count", concept, "multiple", None


def report_candidates(row):
    if row["source"] != "rexgradient" or row.get("view") not in FRONTAL:
        return
    findings = defaultdict(set)
    for entry in row.get("finding_tuples") or []:
        concept, side, zone, _ = entry.split("|")
        if concept in LUNG_FINDINGS:
            findings[concept].add((side, zone))
    uncertain = {str(label).lower().replace(" ", "_") for label in row.get("uncertain_labels", [])}
    text = " ".join((row.get("text_long") or "").lower().split())
    for concept, locations in findings.items():
        if len(locations) != 1 or concept in uncertain:
            continue
        side, zone = next(iter(locations))
        if side not in AXES["laterality"]:
            continue
        # Require the source report to corroborate the derived positive tuple in
        # one clause, with neither negation nor uncertainty near the mention.
        finding = {
            "effusion": r"(?:pleural )?effusions?",
            "lung_opacity": r"opacit(?:y|ies)",
            "infiltration": r"infiltrat\w*",
        }.get(concept, rf"{concept}s?")
        aliases = {
            "upper_apex": r"(?:upper|apex|apical)",
            "lower_base": r"(?:lower|basilar|base|basal)",
            "mid": r"(?:mid|middle)",
        }
        confirmed = False
        for clause in re.split(r"[.;:\n]", text):
            if not (re.search(rf"\b{finding}\b", clause) and re.search(rf"\b{side}\b", clause)):
                continue
            opposite = "right" if side == "left" else "left"
            if re.search(
                rf"\b(?:{opposite}|bilateral\w*|no|not|without|negative|resolved|possible|possibly|questionable|suspect\w*|may|could|cannot)\b",
                clause,
            ):
                continue
            if zone in aliases and not re.search(rf"\b{aliases[zone]}\b", clause):
                continue
            other_zone = {"upper_apex": "lower_base", "lower_base": "upper_apex"}.get(zone)
            if other_zone and re.search(rf"\b{aliases[other_zone]}\b", clause):
                continue
            confirmed = True
            break
        if not confirmed:
            continue
        yield "laterality", concept, side, zone
        if zone in {"upper_apex", "lower_base"}:
            yield "zone", concept, {"upper_apex": "upper", "lower_base": "lower"}[zone], side


def pair_prompt(axis, finding, value):
    name = EN_FINDINGS.get(finding, finding.replace("_", " "))
    if axis == "laterality":
        location = "hemithorax" if finding in {"effusion", "pneumothorax", "pleural_thickening"} else "lung"
        return f"{name.capitalize()} in the {value} {location}."
    if axis == "zone":
        return f"{name.capitalize()} projecting over the {value} lung zone."
    return (
        f"{value.capitalize()} distinct foci of {name}."
        if value == "multiple"
        else f"Single distinct focus of {name}."
    )


def sample_group(group, sides, rng):
    first, second = (list(group[value]) for value in sides)
    rng.shuffle(first)
    rng.shuffle(second)
    # Visit a broad set of images before reusing them. A large ReX cohort
    # should never force materialization of its Cartesian product.
    for offset in range(len(second)):
        for index, left in enumerate(first):
            yield left, second[(index + offset) % len(second)]


def mine_pairs(buckets, rng, target=1200, reuse_cap=24):
    results = {}
    seen = set()
    for axis, sides in AXES.items():
        groups = [
            ((finding, source, context), sample_group(group, sides, rng))
            for (kind, finding, source, context), group in buckets.items()
            if kind == axis and all(group.get(value) for value in sides)
        ]
        rng.shuffle(groups)
        active = deque(groups)
        use = Counter()
        pairs = []
        while active and len(pairs) < target:
            key, candidates = active.popleft()
            finding, source, _ = key
            for (img1, id1, patient1), (img2, id2, patient2) in candidates:
                image_pair = tuple(sorted((img1, img2)))
                if (
                    img1 == img2
                    or patient1
                    and patient1 == patient2
                    or image_pair in seen
                    or max(use[img1], use[img2]) >= reuse_cap
                ):
                    continue
                seen.add(image_pair)
                for image in image_pair:
                    use[image] += 1
                pairs.append(
                    {
                        "img1": img1,
                        "text1": pair_prompt(axis, finding, sides[0]),
                        "img2": img2,
                        "text2": pair_prompt(axis, finding, sides[1]),
                        "axis": axis,
                        "finding": finding,
                        "source": source,
                        "id1": id1,
                        "id2": id2,
                        "values": list(sides),
                    }
                )
                active.append((key, candidates))
                break
        results[axis] = pairs
    balanced = min(map(len, results.values()))
    return {axis: pairs[:balanced] for axis, pairs in results.items()}, {
        axis: len(pairs) for axis, pairs in results.items()
    }


def link(source, target):
    if not source.exists():
        raise FileNotFoundError(source)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() and not target.is_symlink():
        raise FileExistsError(target)
    target.unlink(missing_ok=True)
    target.symlink_to(source)


def build(stage):
    (ids, patients, hashes, dhashes, provenance, chest_to_nih, chest_train_ids, chest_instances, siim_alias, audit) = (
        evaluation_index()
    )
    logging.info("%s", "Evaluation index loaded")
    counts, excluded, missing_patients = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    spatial_counts, spatial_by_source = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    diversity = defaultdict(lambda: defaultdict(set))
    examples = defaultdict(lambda: defaultdict(list))
    caption_lengths = defaultdict(Counter)
    buckets = defaultdict(lambda: defaultdict(list))
    image_records = {}
    eval_matches = {"patient_id": 0, "image_id": 0, "fingerprint": 0}
    rng = random.Random(2027)
    regions = fracatlas_regions()

    def overlap(row):
        row_ids, row_patients = identities(row, chest_to_nih)
        return (bool(row_ids & ids), bool(row_patients & patients), bool(provenance.get(row["id"], set()) & hashes))

    for subdir, old, new in (
        (DATA, "train_v6.jsonl", "train_v7.jsonl"),
        (MASKS, "seg_v6_train.jsonl", "seg_v7_train.jsonl"),
    ):
        folder = stage / subdir
        folder.mkdir(parents=True)
        with (folder / new).open("w", encoding="utf-8") as output:
            for row in rows(V6 / subdir / old):
                source = row["source"]
                image = V6 / subdir / row["image"]
                if subdir == MASKS and source == "siim_pneumothorax" and image.stem in siim_alias:
                    row["image_id"] = siim_alias[image.stem]
                if subdir == MASKS and source == "chestx_det" and image.stem in chest_to_nih:
                    row["image_id"] = image.stem
                    row["patient_id"] = str(int(chest_to_nih[image.stem].split("_")[0]))
                counts[new + ":input"][source] += 1
                image_hit, patient_hit, fingerprint_hit = overlap(row)
                reasons = [
                    reason
                    for reason, hit in zip(
                        ("image_id", "patient_id", "fingerprint"),
                        (image_hit, patient_hit, fingerprint_hit),
                        strict=False,
                    )
                    if hit
                ]
                if not image.is_file():
                    reasons.append("missing_train_image")
                if subdir == DATA and not reasons and not provenance.get(row["id"]):
                    with Image.open(image) as im:
                        if fingerprint(im) in hashes:
                            reasons.append("fingerprint")
                if subdir == MASKS and not reasons:
                    if source == "chestx_det":
                        if image.stem not in chest_train_ids:
                            reasons.append("not_in_chestx_det_train_parquet")
                        if image.stem not in chest_to_nih:
                            reasons.append("missing_chestx_det_nih_patient_link")
                    if source == "siim_pneumothorax" and image.stem not in siim_alias:
                        reasons.append("not_in_siim_train_parquet")
                    with Image.open(image) as im:
                        if fingerprint(im) in hashes or (row["modality"] == "cxr" and legacy_dhash(im) in dhashes):
                            reasons.append("fingerprint")
                if reasons:
                    excluded[new + ":" + source].update(reasons)
                if subdir == DATA:
                    image_records[row["image"]] = image_records.get(row["image"], False) or bool(reasons)
                if reasons:
                    continue

                row_ids, row_patients = identities(row, chest_to_nih)
                if not row_patients:
                    missing_patients[new][source] += 1
                if subdir == DATA:
                    if source in {"grazpedwri", "fracatlas"}:
                        improve_msk(row, regions, rng)
                        polarity = "positive" if row["pos_labels"] else "negative"
                        for field in MSK_FIELDS:
                            diversity[f"{source}:{polarity}"][field].add(row[field])
                        samples = examples[source][polarity]
                        if len(samples) < 3 and row["text_short"] not in {r["text_short"] for r in samples}:
                            samples.append({key: row[key] for key in ("id", *MSK_FIELDS)})
                    if source in LONG_SOURCES:
                        captions = sub_captions(row.get("text_long"))
                        caption_lengths[source][len(captions)] += 1
                        if captions:
                            row["sub_captions"] = captions
                    candidates = report_candidates(row)
                else:
                    row["pos_spatial_meta"] = seg_metadata(row)
                    for meta in row["pos_spatial_meta"].values():
                        for field in ("laterality", "zone", "count_bucket"):
                            spatial_counts[field][meta[field]] += 1
                            spatial_by_source[source][field][meta[field]] += 1
                        spatial_counts["hard_negative"]["available" if meta["hard_neg_loc_en"] else "unavailable"] += 1
                    instances = chest_instances.get(image.stem, {}) if source == "chestx_det" else {}
                    candidates = mask_candidates(row, instances)
                write_row(output, row)
                counts[new][source] += 1
                path = (subdir / row["image"]).as_posix()
                for axis, concept, value, context in candidates:
                    patient = row.get("patient_id") or next(iter(sorted(row_patients)), None)
                    buckets[(axis, concept, source, context)][value].append((path, row["id"], patient))
        logging.info("%s", f"Wrote {new}: {sum(counts[new].values()):,} rows")

    pairs, available = mine_pairs(buckets, rng)
    with (stage / DATA / "spatial_cf_pairs_v7.jsonl").open("w", encoding="utf-8") as stream:
        for index in range(min(map(len, pairs.values()))):
            for axis in AXES:
                write_row(stream, pairs[axis][index])

    delta_audit = {}
    for path in sorted((V6 / DATA).glob("train_delta_pairs*.jsonl")):
        kept = 0
        skipped = Counter()
        target = stage / DATA / path.name
        with target.open("w", encoding="utf-8") as stream:
            for row in rows(path):
                paths = list(image_paths(row))
                if len(paths) != 2 or any(p not in image_records for p in paths):
                    skipped["image_outside_audited_v6_training"] += 1
                elif any(image_records[p] for p in paths) or any(overlap(row)):
                    skipped["evaluation_overlap_or_missing_image"] += 1
                else:
                    write_row(stream, row)
                    kept += 1
        if not skipped:
            target.unlink()
            link(path, target)
        delta_audit[path.name] = {"rows": kept, "excluded": skipped, "symlink": not skipped}

    # Re-read on-disk outputs and check pair references against the audited
    # training rows, including native identities carried by each pair endpoint.
    eligible = {entry[0]: entry[1] for group in buckets.values() for entries in group.values() for entry in entries}
    for path in (stage / DATA / "train_v7.jsonl", stage / MASKS / "seg_v7_train.jsonl"):
        for row in rows(path):
            for field, hit in zip(("image_id", "patient_id", "fingerprint"), overlap(row), strict=False):
                eval_matches[field] += hit
    for row in rows(stage / DATA / "spatial_cf_pairs_v7.jsonl"):
        for endpoint in ("1", "2"):
            if eligible.get(row["img" + endpoint]) != row["id" + endpoint]:
                raise ValueError(f"Invalid pair endpoint: {row}")
    if any(eval_matches.values()):
        raise ValueError(f"Evaluation leakage in generated manifests: {eval_matches}")

    audit.update(
        {
            "rows_by_source": counts,
            "excluded_training_rows_by_reason": excluded,
            "retained_rows_without_patient_id_or_derivable_alias": missing_patients,
            "retained_evaluation_overlaps": eval_matches,
            "msk_prompt_examples": examples,
            "msk_unique_prompts": {
                key: {field: len(values) for field, values in fields.items()} for key, fields in diversity.items()
            },
            "sub_caption_counts_by_source_and_length": caption_lengths,
            "spatial_meta_distribution": spatial_counts,
            "spatial_meta_by_source": spatial_by_source,
            "spatial_pair_counts": {axis: len(p) for axis, p in pairs.items()},
            "spatial_pair_counts_before_axis_balancing": available,
            "spatial_pair_counts_by_source": {axis: Counter(row["source"] for row in p) for axis, p in pairs.items()},
            "spatial_pair_examples": {axis: p[:3] for axis, p in pairs.items()},
            "legacy_delta_manifests": delta_audit,
            "decisions": {
                "mask": "20x20 sparse uint8; pixel centers; weighted centroid and bilateral mass; eight-connected components",
                "non_cxr": "Spatial prompts refer to displayed image coordinates, with no anatomical orientation claim.",
                "pair_images": "img1 and img2 are relative to the v7 root; paired within source and matched on the other location axis when available.",
                "pair_reuse_cap_per_axis": 24,
                "count_pairs": "ChestX-Det focal annotations and connected components must agree after annotation center deduplication; multiple mask components must be well separated.",
                "delta": "A legacy manifest is linked only when both endpoints of every row are audited v7 training images; otherwise it is filtered.",
                "leakage_scope": "Available patient and image IDs and deterministic aliases, recorded paired perceptual hashes and direct eval image fingerprints; legacy dHash additionally applied to v6 CXR masks. ChestX-Det masks require a known NIH patient alias. Missing patient metadata in other sources limits patient-level verification.",
            },
        }
    )
    for name in ("images", "train_images"):
        link(V6 / DATA / name, stage / DATA / name)
    for path in sorted((V6 / DATA).glob("eval_*.jsonl")):
        link(path, stage / DATA / path.name)
    for name in ("images", "seg_v6_loc_dev.jsonl"):
        link(V6 / MASKS / name, stage / MASKS / name)
    (stage / "audit_v7_2d_seg.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logging.info("%s %s", "Balanced pairs per axis:", audit["spatial_pair_counts"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-v7-", dir=OUT) as tmp:
        stage = Path(tmp)
        build(stage)
        for subdir in (DATA, MASKS):
            (OUT / subdir).mkdir(parents=True, exist_ok=True)
            for path in sorted((stage / subdir).iterdir()):
                path.replace(OUT / subdir / path.name)
        (stage / "audit_v7_2d_seg.json").replace(OUT / "audit_v7_2d_seg.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
