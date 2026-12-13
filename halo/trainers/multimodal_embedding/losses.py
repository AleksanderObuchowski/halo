"""Contrastive post-training losses for Radstral: Vanilla InfoNCE, CorLIP-PU, RadDelta, and 2D-to-3D Distillation."""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_KNOWN_NORMAL_ONTOLOGIES = frozenset({"nih14", "cxr14_rex", "ct_rate_18"})
_CXR_SHARED_ONTOLOGIES = frozenset({"nih14", "cxr14_rex"})

NIH14_CLASSES: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)

# Smooth inverse-frequency positive weights (capped at 4.0) calibrated for rare NIH14 thoracic findings.
NIH14_POS_WEIGHTS: tuple[float, ...] = (
    1.8,  # Atelectasis
    3.0,  # Cardiomegaly
    2.5,  # Consolidation
    3.2,  # Edema
    1.6,  # Effusion
    3.0,  # Emphysema
    3.6,  # Fibrosis
    4.0,  # Hernia
    1.4,  # Infiltration
    2.4,  # Mass
    2.4,  # Nodule
    2.8,  # Pleural_Thickening
    3.6,  # Pneumonia
    2.4,  # Pneumothorax
)

CXR_EXTRA_6_CLASSES: tuple[str, ...] = (
    "Support_Devices",
    "Aortic_Enlargement",
    "Calcification",
    "ILD",
    "Lung_Opacity",
    "Fracture",
)

CXR20_CLASSES: tuple[str, ...] = NIH14_CLASSES + CXR_EXTRA_6_CLASSES
CXR20_POS_WEIGHTS: tuple[float, ...] = NIH14_POS_WEIGHTS + (
    2.0,  # Support_Devices
    2.6,  # Aortic_Enlargement
    2.4,  # Calcification
    2.8,  # ILD
    1.6,  # Lung_Opacity
    3.0,  # Fracture
)

CXR_EXTRA_4_V6_CLASSES: tuple[str, ...] = (
    "Mediastinal_Shift",
    "Pleural_Other",
    "Bone_Lesion",
    "Tracheal_Deviation",
)

CXR24_CLASSES: tuple[str, ...] = CXR20_CLASSES + CXR_EXTRA_4_V6_CLASSES
CXR24_POS_WEIGHTS: tuple[float, ...] = CXR20_POS_WEIGHTS + (
    3.2,  # Mediastinal_Shift
    2.6,  # Pleural_Other
    3.0,  # Bone_Lesion
    3.2,  # Tracheal_Deviation
)

ABD12_CLASSES: tuple[str, ...] = (
    "Splenomegaly",
    "Hepatomegaly",
    "Hepatic_Steatosis",
    "Liver_Lesion",
    "Kidney_Lesion",
    "Pancreas_Lesion",
    "Colon_Lesion",
    "Ascites",
    "Gallstones",
    "Aortic_Calcification",
    "Adrenal_Lesion",
    "Lymphadenopathy",
)
ABD12_POS_WEIGHTS: tuple[float, ...] = (2.6, 2.6, 2.4, 2.2, 2.2, 2.8, 2.8, 2.8, 2.8, 2.2, 3.0, 2.4)

MRI_ORGAN_CLASSES: tuple[str, ...] = (
    "Spleen",
    "Liver",
    "Kidney",
    "Pancreas",
    "Stomach",
    "Aorta",
    "Heart",
    "Lung",
)
MRI_ORGAN_POS_WEIGHTS: tuple[float, ...] = (1.5, 1.5, 1.5, 1.8, 1.8, 1.8, 1.8, 1.8)

CT_RATE_18_CLASSES: tuple[str, ...] = (
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
)

CT_RATE_18_POS_WEIGHTS: tuple[float, ...] = (
    2.4,  # Medical material
    1.8,  # Arterial wall calcification
    2.4,  # Cardiomegaly
    2.8,  # Pericardial effusion
    2.0,  # Coronary artery wall calcification
    2.6,  # Hiatal hernia
    2.0,  # Lymphadenopathy
    2.2,  # Emphysema
    2.0,  # Atelectasis
    1.0,  # Lung nodule (46% prevalence in CT-RATE; avoid false-positive inflation)
    1.1,  # Lung opacity (34.5% prevalence)
    2.0,  # Pulmonary fibrotic sequela
    2.4,  # Pleural effusion
    2.8,  # Mosaic attenuation pattern
    2.6,  # Peribronchial thickening
    2.2,  # Consolidation
    2.6,  # Bronchiectasis
    2.8,  # Interlobular septal thickening
)

_CXR_DISPLAY_NAMES: dict[str, str] = {
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Consolidation": "pulmonary consolidation",
    "Edema": "pulmonary edema",
    "Effusion": "pleural effusion",
    "Emphysema": "pulmonary emphysema",
    "Fibrosis": "pulmonary fibrosis",
    "Hernia": "hiatal hernia",
    "Infiltration": "pulmonary infiltration",
    "Mass": "lung mass",
    "Nodule": "pulmonary nodule",
    "Pleural_Thickening": "pleural thickening",
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
    "Support_Devices": "medical support devices, lines, tubes, or pacemaker",
    "Aortic_Enlargement": "aortic enlargement or tortuous thoracic aorta",
    "Calcification": "thoracic or vascular calcification",
    "ILD": "interstitial lung disease or reticular interstitial opacities",
    "Lung_Opacity": "pulmonary opacity or airspace shadowing",
    "Fracture": "thoracic rib or bone fracture",
    "Mediastinal_Shift": "mediastinal shift or mediastinal displacement",
    "Pleural_Other": "pleural abnormality, pleural plaque, or blunted costophrenic angle",
    "Bone_Lesion": "thoracic bone lesion, osseous abnormality, or rib lesion",
    "Tracheal_Deviation": "tracheal deviation or shift",
}

_CXR_DISPLAY_NAMES_ES: dict[str, str] = {
    "Atelectasis": "atelectasia",
    "Cardiomegaly": "cardiomegalia",
    "Consolidation": "consolidación pulmonar",
    "Edema": "edema pulmonar",
    "Effusion": "derrame pleural",
    "Emphysema": "enfisema pulmonar",
    "Fibrosis": "fibrosis pulmonar",
    "Hernia": "hernia de hiato",
    "Infiltration": "infiltrado pulmonar",
    "Mass": "masa pulmonar",
    "Nodule": "nódulo pulmonar",
    "Pleural_Thickening": "engrosamiento pleural",
    "Pneumonia": "neumonía",
    "Pneumothorax": "neumotórax",
    "Support_Devices": "dispositivos médicos de soporte, tubos o catéteres",
    "Aortic_Enlargement": "elongación o dilatación de la aorta torácica",
    "Calcification": "calcificación torácica o vascular",
    "ILD": "enfermedad pulmonar intersticial",
    "Lung_Opacity": "opacidad pulmonar",
    "Fracture": "fractura costal u ósea torácica",
    "Mediastinal_Shift": "desplazamiento mediastínico",
    "Pleural_Other": "alteración pleural o pinzamiento del seno costofrénico",
    "Bone_Lesion": "lesión ósea torácica",
    "Tracheal_Deviation": "desviación traqueal",
}

_CXR_DISPLAY_NAMES_PL: dict[str, str] = {
    "Atelectasis": "niedodma płuca",
    "Cardiomegaly": "kardiomegalia",
    "Consolidation": "konsolidacja płucna",
    "Edema": "obrzęk płuc",
    "Effusion": "płyn w jamie opłucnej",
    "Emphysema": "rozedma płuc",
    "Fibrosis": "włóknienie płuc",
    "Hernia": "przepuklina rozworu przełykowego",
    "Infiltration": "naciek zapalny w płucach",
    "Mass": "guz płuca",
    "Nodule": "guzek płucny",
    "Pleural_Thickening": "zgrubienie opłucnej",
    "Pneumonia": "zapalenie płuc",
    "Pneumothorax": "odma opłucnowa",
    "Support_Devices": "urządzenia medyczne, cewniki, rurki lub stymulator",
    "Aortic_Enlargement": "poszerzenie lub wydłużenie aorty piersiowej",
    "Calcification": "zwapnienia naczyniowe lub płucne",
    "ILD": "śródmiąższowa choroba płuc",
    "Lung_Opacity": "zacienienie miąższu płucnego",
    "Fracture": "złamanie żeber lub kości klatki piersiowej",
    "Mediastinal_Shift": "przesunięcie śródpiersia",
    "Pleural_Other": "inne zmiany opłucnowe lub spłycenie kąta przeponowo-żebrowego",
    "Bone_Lesion": "zmiana kostna w obrębie klatki piersiowej",
    "Tracheal_Deviation": "przemieszczenie tchawicy",
}

_ABD_DISPLAY_NAMES: dict[str, str] = {
    "Splenomegaly": "splenomegaly or enlarged spleen",
    "Hepatomegaly": "hepatomegaly or enlarged liver",
    "Hepatic_Steatosis": "hepatic steatosis or fatty liver",
    "Liver_Lesion": "focal liver lesion, hepatic mass, or cyst",
    "Kidney_Lesion": "renal lesion, kidney mass, or renal cyst",
    "Pancreas_Lesion": "pancreatic lesion or pancreatic mass",
    "Colon_Lesion": "colonic wall thickening or colon lesion",
    "Ascites": "ascites or free intraperitoneal fluid",
    "Gallstones": "gallstones or cholelithiasis",
    "Aortic_Calcification": "abdominal aortic wall calcification",
    "Adrenal_Lesion": "adrenal nodule or adrenal lesion",
    "Lymphadenopathy": "abdominal or retroperitoneal lymphadenopathy",
}

_ABD_DISPLAY_NAMES_PL: dict[str, str] = {
    "Splenomegaly": "powiększenie śledziony (splenomegalia)",
    "Hepatomegaly": "powiększenie wątroby (hepatomegalia)",
    "Hepatic_Steatosis": "stłuszczenie wątroby",
    "Liver_Lesion": "zmiana ogniskowa lub guz wątroby",
    "Kidney_Lesion": "zmiana ogniskowa, guz lub torbiel nerki",
    "Pancreas_Lesion": "zmiana ogniskowa lub guz trzustki",
    "Colon_Lesion": "zmiana w obrębie jelita grubego",
    "Ascites": "wodobrzusze lub wolny płyn w jamie otrzewnej",
    "Gallstones": "kamica żółciowa",
    "Aortic_Calcification": "zwapnienia w ścianie aorty brzusznej",
    "Adrenal_Lesion": "guzek lub zmiana nadnercza",
    "Lymphadenopathy": "powiększone węzły chłonne jamy brzusznej",
}

_ABD_DISPLAY_NAMES_ES: dict[str, str] = {
    "Splenomegaly": "esplenomegalia",
    "Hepatomegaly": "hepatomegalia",
    "Hepatic_Steatosis": "esteatosis hepática",
    "Liver_Lesion": "lesión focal hepática",
    "Kidney_Lesion": "lesión o quiste renal",
    "Pancreas_Lesion": "lesión pancreática",
    "Colon_Lesion": "lesión colónica",
    "Ascites": "ascitis o líquido libre abdominal",
    "Gallstones": "colelitiasis",
    "Aortic_Calcification": "calcificación de la aorta abdominal",
    "Adrenal_Lesion": "lesión suprarrenal",
    "Lymphadenopathy": "linfadenopatía abdominal",
}

_MRI_ORGAN_NAMES_PL: dict[str, str] = {
    "Spleen": "śledziona",
    "Liver": "wątroba",
    "Kidney": "nerka",
    "Pancreas": "trzustka",
    "Stomach": "żołądek",
    "Aorta": "aorta",
    "Heart": "serce",
    "Lung": "płuca",
}

_MRI_ORGAN_NAMES_ES: dict[str, str] = {
    "Spleen": "bazo",
    "Liver": "hígado",
    "Kidney": "riñón",
    "Pancreas": "páncreas",
    "Stomach": "estómago",
    "Aorta": "aorta",
    "Heart": "corazón",
    "Lung": "pulmones",
}

_CT_DISPLAY_NAMES_ES: dict[str, str] = {
    "Medical material": "material médico",
    "Arterial wall calcification": "calcificación de la pared arterial",
    "Cardiomegaly": "cardiomegalia",
    "Pericardial effusion": "derrame pericárdico",
    "Coronary artery wall calcification": "calcificación coronaria",
    "Hiatal hernia": "hernia de hiato",
    "Lymphadenopathy": "linfadenopatía",
    "Emphysema": "enfisema pulmonar",
    "Atelectasis": "atelectasia",
    "Lung nodule": "nódulo pulmonar",
    "Lung opacity": "opacidad pulmonar",
    "Pulmonary fibrotic sequela": "secuela fibrótica pulmonar",
    "Pleural effusion": "derrame pleural",
    "Mosaic attenuation pattern": "patrón de atenuación en mosaico",
    "Peribronchial thickening": "engrosamiento peribronquial",
    "Consolidation": "consolidación pulmonar",
    "Bronchiectasis": "bronquiectasias",
    "Interlobular septal thickening": "engrosamiento septal interlobulillar",
}

_CT_DISPLAY_NAMES_PL: dict[str, str] = {
    "Medical material": "materiał medyczny",
    "Arterial wall calcification": "zwapnienia ścian tętnic",
    "Cardiomegaly": "kardiomegalia",
    "Pericardial effusion": "płyn w worku osierdziowym",
    "Coronary artery wall calcification": "zwapnienia tętnic wieńcowych",
    "Hiatal hernia": "przepuklina rozworu przełykowego",
    "Lymphadenopathy": "limfadenopatia",
    "Emphysema": "rozedma płuc",
    "Atelectasis": "niedodma",
    "Lung nodule": "guzek płucny",
    "Lung opacity": "zacienienie płucne",
    "Pulmonary fibrotic sequela": "zmiany włókniste płuc",
    "Pleural effusion": "płyn w jamie opłucnej",
    "Mosaic attenuation pattern": "mozaikowe upowietrznienie płuc",
    "Peribronchial thickening": "pogrubienie ścian oskrzeli",
    "Consolidation": "konsolidacja miąższu płucnego",
    "Bronchiectasis": "rozstrzenie oskrzeli",
    "Interlobular septal thickening": "pogrubienie przegród międzyzrazikowych",
}

_CXR_POS_TEMPLATES: tuple[str, ...] = (
    "Chest radiograph showing {finding}.",
    "Chest X-ray demonstrating {finding}.",
    "Thoracic radiograph with evidence of {finding}.",
    "Findings on chest X-ray include {finding}.",
    "Radiographic appearance consistent with {finding}.",
)

_CXR_NEG_TEMPLATES: tuple[str, ...] = (
    "Chest radiograph with no evidence of {finding}.",
    "Chest X-ray without {finding}.",
    "No {finding} is identified on this chest radiograph.",
    "Thoracic radiograph negative for {finding}.",
    "No radiographic signs of {finding}.",
)

_CXR_POS_TEMPLATES_ES: tuple[str, ...] = (
    "Radiografía de tórax con hallazgos de {finding}.",
    "Radiografía torácica que muestra {finding}.",
    "Imagen de tórax compatible con {finding}.",
)

_CXR_NEG_TEMPLATES_ES: tuple[str, ...] = (
    "Radiografía de tórax sin evidencia de {finding}.",
    "Radiografía torácica sin signos de {finding}.",
    "No se identifica {finding} en la radiografía de tórax.",
)

_CXR_POS_TEMPLATES_PL: tuple[str, ...] = (
    "RTG klatki piersiowej wykazujące {finding}.",
    "Zdjęcie rentgenowskie klatki piersiowej z cechami: {finding}.",
    "Obraz RTG klatki piersiowej wskazujący na: {finding}.",
)

_CXR_NEG_TEMPLATES_PL: tuple[str, ...] = (
    "RTG klatki piersiowej bez cech: {finding}.",
    "Zdjęcie rentgenowskie klatki piersiowej bez objawów: {finding}.",
    "Nie stwierdza się w badaniu RTG klatki piersiowej: {finding}.",
)

_CT_POS_TEMPLATES: tuple[str, ...] = (
    "3D chest CT demonstrating {finding}.",
    "Volumetric thoracic CT scan showing {finding}.",
    "Chest CT findings include {finding}.",
    "Thoracic computed tomography with evidence of {finding}.",
)

_CT_NEG_TEMPLATES: tuple[str, ...] = (
    "3D chest CT with no evidence of {finding}.",
    "Volumetric thoracic CT scan without {finding}.",
    "No {finding} detected on chest CT.",
    "Thoracic computed tomography negative for {finding}.",
)

_CT_POS_TEMPLATES_ES: tuple[str, ...] = (
    "TC torácica 3D que muestra {finding}.",
    "Tomografía computarizada de tórax con hallazgos de {finding}.",
)

_CT_NEG_TEMPLATES_ES: tuple[str, ...] = (
    "TC torácica 3D sin evidencia de {finding}.",
    "Tomografía computarizada de tórax sin signos de {finding}.",
)

_CT_POS_TEMPLATES_PL: tuple[str, ...] = (
    "Tomografia komputerowa klatki piersiowej 3D wykazująca: {finding}.",
    "Badanie TK klatki piersiowej z cechami: {finding}.",
)

_CT_NEG_TEMPLATES_PL: tuple[str, ...] = (
    "Tomografia komputerowa klatki piersiowej 3D bez cech: {finding}.",
    "Badanie TK klatki piersiowej bez objawów: {finding}.",
)

_ABD_POS_TEMPLATES: tuple[str, ...] = (
    "3D abdominal CT demonstrating {finding}.",
    "Abdominal CT scan showing {finding}.",
)
_ABD_NEG_TEMPLATES: tuple[str, ...] = (
    "3D abdominal CT with no evidence of {finding}.",
    "Abdominal CT negative for {finding}.",
)
_ABD_POS_TEMPLATES_PL: tuple[str, ...] = ("Badanie TK jamy brzusznej wykazujące: {finding}.",)
_ABD_NEG_TEMPLATES_PL: tuple[str, ...] = ("Badanie TK jamy brzusznej bez cech: {finding}.",)
_ABD_POS_TEMPLATES_ES: tuple[str, ...] = ("TC abdominal 3D que muestra {finding}.",)
_ABD_NEG_TEMPLATES_ES: tuple[str, ...] = ("TC abdominal 3D sin evidencia de {finding}.",)

_MRI_POS_TEMPLATES: tuple[str, ...] = ("3D body MRI clearly visualizing the {finding}.",)
_MRI_NEG_TEMPLATES: tuple[str, ...] = ("3D body MRI outside the field of view of the {finding}.",)
_MRI_POS_TEMPLATES_PL: tuple[str, ...] = ("Badanie MRI 3D uwidaczniające narząd: {finding}.",)
_MRI_NEG_TEMPLATES_PL: tuple[str, ...] = ("Badanie MRI 3D nieobejmujące narządu: {finding}.",)
_MRI_POS_TEMPLATES_ES: tuple[str, ...] = ("Resonancia magnética 3D que muestra el órgano: {finding}.",)
_MRI_NEG_TEMPLATES_ES: tuple[str, ...] = ("Resonancia magnética 3D sin visualización de: {finding}.",)


def sample_prototype_prompts(
    ontology: str,
    rng: random.Random | None = None,
    *,
    multilingual_prob: float = 0.0,
) -> tuple[list[str], list[str]]:
    """Sample randomized clinical positive/negative prompt pairs (EN, with optional ES/PL)."""
    picker = rng if rng is not None else random
    lang = "en"
    if multilingual_prob > 0.0 and picker.random() < multilingual_prob:
        lang = picker.choice(("es", "pl"))

    if ontology in _CXR_SHARED_ONTOLOGIES or ontology in ("cxr20", "cxr24"):
        if lang == "es":
            names, pos_t, neg_t = _CXR_DISPLAY_NAMES_ES, _CXR_POS_TEMPLATES_ES, _CXR_NEG_TEMPLATES_ES
        elif lang == "pl":
            names, pos_t, neg_t = _CXR_DISPLAY_NAMES_PL, _CXR_POS_TEMPLATES_PL, _CXR_NEG_TEMPLATES_PL
        else:
            names, pos_t, neg_t = _CXR_DISPLAY_NAMES, _CXR_POS_TEMPLATES, _CXR_NEG_TEMPLATES
        if ontology == "cxr24":
            cls_list: tuple[str, ...] = CXR24_CLASSES
        elif ontology == "cxr20":
            cls_list = CXR20_CLASSES
        else:
            cls_list = NIH14_CLASSES
        pos_prompts, neg_prompts = [], []
        for cls_name in cls_list:
            disp = names.get(cls_name, cls_name.replace("_", " ").lower())
            pos_prompts.append(picker.choice(pos_t).format(finding=disp))
            neg_prompts.append(picker.choice(neg_t).format(finding=disp))
        return pos_prompts, neg_prompts
    if ontology == "ct_rate_18":
        if lang == "es":
            names, pos_t, neg_t = _CT_DISPLAY_NAMES_ES, _CT_POS_TEMPLATES_ES, _CT_NEG_TEMPLATES_ES
        elif lang == "pl":
            names, pos_t, neg_t = _CT_DISPLAY_NAMES_PL, _CT_POS_TEMPLATES_PL, _CT_NEG_TEMPLATES_PL
        else:
            names, pos_t, neg_t = {}, _CT_POS_TEMPLATES, _CT_NEG_TEMPLATES
        pos_prompts, neg_prompts = [], []
        for cls_name in CT_RATE_18_CLASSES:
            disp = names.get(cls_name, cls_name.replace("_", " ").lower())
            pos_prompts.append(picker.choice(pos_t).format(finding=disp))
            neg_prompts.append(picker.choice(neg_t).format(finding=disp))
        return pos_prompts, neg_prompts
    if ontology == "abdomen_12":
        if lang == "es":
            names, pos_t, neg_t = _ABD_DISPLAY_NAMES_ES, _ABD_POS_TEMPLATES_ES, _ABD_NEG_TEMPLATES_ES
        elif lang == "pl":
            names, pos_t, neg_t = _ABD_DISPLAY_NAMES_PL, _ABD_POS_TEMPLATES_PL, _ABD_NEG_TEMPLATES_PL
        else:
            names, pos_t, neg_t = _ABD_DISPLAY_NAMES, _ABD_POS_TEMPLATES, _ABD_NEG_TEMPLATES
        pos_prompts, neg_prompts = [], []
        for cls_name in ABD12_CLASSES:
            disp = names.get(cls_name, cls_name.replace("_", " ").lower())
            pos_prompts.append(picker.choice(pos_t).format(finding=disp))
            neg_prompts.append(picker.choice(neg_t).format(finding=disp))
        return pos_prompts, neg_prompts
    if ontology == "mri_organ":
        if lang == "es":
            names, pos_t, neg_t = _MRI_ORGAN_NAMES_ES, _MRI_POS_TEMPLATES_ES, _MRI_NEG_TEMPLATES_ES
        elif lang == "pl":
            names, pos_t, neg_t = _MRI_ORGAN_NAMES_PL, _MRI_POS_TEMPLATES_PL, _MRI_NEG_TEMPLATES_PL
        else:
            names, pos_t, neg_t = {}, _MRI_POS_TEMPLATES, _MRI_NEG_TEMPLATES
        pos_prompts, neg_prompts = [], []
        for cls_name in MRI_ORGAN_CLASSES:
            disp = names.get(cls_name, cls_name.lower())
            pos_prompts.append(picker.choice(pos_t).format(finding=disp))
            neg_prompts.append(picker.choice(neg_t).format(finding=disp))
        return pos_prompts, neg_prompts
    raise ValueError(f"Unsupported prototype ontology: {ontology!r}")


def clamped_scale(logit_scale: torch.Tensor, max_scale: float = 100.0) -> torch.Tensor:
    """Return exp(logit_scale) clamped to [1.0, max_scale] in float32."""
    return logit_scale.float().exp().clamp(min=1.0, max=max_scale)


def build_corlip_pu_targets(
    metas: list[dict[str, Any]],
    device: torch.device,
    pu_unknown_weight: float = 0.25,
    normal_compat: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build vectorized assertion-compatible soft targets and PU false-negative suppression weights."""
    bsz = len(metas)
    if bsz == 0:
        empty = torch.empty((0, 0), device=device, dtype=torch.float32)
        return empty, empty

    onts = [m.get("known_ontology") for m in metas]
    pos_sets = [set(m.get("pos_labels") or []) for m in metas]
    is_norm = torch.tensor(
        [
            bool(m.get("is_normal", False)) or (len(p) == 0 and o in _KNOWN_NORMAL_ONTOLOGIES)
            for m, p, o in zip(metas, pos_sets, onts, strict=True)
        ],
        dtype=torch.bool,
    )
    has_pos = torch.tensor([len(p) > 0 for p in pos_sets], dtype=torch.bool)

    # Encode patient IDs (0 = missing/None) and normalized ontology groups (0 = missing/None).
    pid_map: dict[Any, int] = {}
    pid_ids = torch.zeros(bsz, dtype=torch.long)
    ont_map: dict[str, int] = {}
    ont_ids = torch.zeros(bsz, dtype=torch.long)
    is_cxr = torch.zeros(bsz, dtype=torch.bool)
    label_map: dict[str, int] = {}

    for i, (m, o, pset) in enumerate(zip(metas, onts, pos_sets, strict=True)):
        pid = m.get("patient_id")
        if pid:
            pid_ids[i] = pid_map.setdefault(pid, len(pid_map) + 1)
        if o is not None:
            o_key = "__cxr_shared__" if o in _CXR_SHARED_ONTOLOGIES else str(o)
            ont_ids[i] = ont_map.setdefault(o_key, len(ont_map) + 1)
            if o in _CXR_SHARED_ONTOLOGIES:
                is_cxr[i] = True
        for lbl in pset:
            if lbl not in label_map:
                label_map[lbl] = len(label_map)

    if label_map:
        label_mat = torch.zeros((bsz, len(label_map)), dtype=torch.float32)
        for i, pset in enumerate(pos_sets):
            for lbl in pset:
                label_mat[i, label_map[lbl]] = 1.0
        inter = label_mat @ label_mat.t()
        counts = label_mat.sum(dim=-1)
        union = counts.unsqueeze(1) + counts.unsqueeze(0) - inter
    else:
        inter = torch.zeros((bsz, bsz), dtype=torch.float32)
        union = torch.zeros((bsz, bsz), dtype=torch.float32)

    jacc = inter / union.clamp_min(1.0)
    exact_label_match = inter == union  # True when both empty or identical sets

    eye_mask = torch.eye(bsz, dtype=torch.bool)
    off_diag = ~eye_mask

    same_patient = off_diag & (pid_ids.unsqueeze(1) > 0) & (pid_ids.unsqueeze(1) == pid_ids.unsqueeze(0))
    same_ont = off_diag & (~same_patient) & (ont_ids.unsqueeze(1) > 0) & (ont_ids.unsqueeze(1) == ont_ids.unsqueeze(0))
    diff_ont = off_diag & (~same_patient) & (~same_ont)

    both_norm = is_norm.unsqueeze(1) & is_norm.unsqueeze(0)
    both_pos = has_pos.unsqueeze(1) & has_pos.unsqueeze(0)
    pos_overlap = both_pos & (inter > 0)
    pos_disjoint = both_pos & (inter == 0)

    compat = torch.eye(bsz, dtype=torch.float32)
    neg_w = torch.ones((bsz, bsz), dtype=torch.float32)

    # 1. Same patient pairs
    compat = torch.where(same_patient & exact_label_match, torch.full_like(compat, 0.5), compat)
    compat = torch.where(same_patient & (~exact_label_match), torch.zeros_like(compat), compat)
    neg_w = torch.where(same_patient, torch.full_like(neg_w, 0.25), neg_w)

    # 2. Same ontology (non-same-patient)
    same_ont_norm = same_ont & both_norm
    same_ont_ovl = same_ont & (~both_norm) & pos_overlap
    same_ont_cxr_disjoint = same_ont & (~both_norm) & pos_disjoint & is_cxr.unsqueeze(1)

    compat = torch.where(same_ont_norm, torch.full_like(compat, normal_compat), compat)
    neg_w = torch.where(same_ont_norm, torch.full_like(neg_w, 0.15), neg_w)

    compat = torch.where(same_ont_ovl, 0.85 * jacc, compat)
    neg_w = torch.where(same_ont_ovl, (1.0 - jacc).clamp_min(0.15), neg_w)

    neg_w = torch.where(same_ont_cxr_disjoint, torch.full_like(neg_w, 1.0 - pu_unknown_weight * 0.5), neg_w)

    # 3. Different ontology with overlapping positive labels
    diff_ont_ovl = diff_ont & pos_overlap
    compat = torch.where(diff_ont_ovl, 0.5 * jacc, compat)
    neg_w = torch.where(diff_ont_ovl, (1.0 - 0.7 * jacc).clamp_min(0.3), neg_w)

    soft_targets = compat / compat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return soft_targets.to(device), neg_w.to(device)


class VanillaInfoNCELoss(nn.Module):
    """Standard symmetric CLIP/Clipstral InfoNCE contrastive loss."""

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        logit_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = vis_embeds.shape[0]
        scale = clamped_scale(logit_scale)
        logits = scale * (vis_embeds.float() @ txt_embeds.float().t())
        labels = torch.arange(bsz, device=vis_embeds.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            pos_cos = (vis_embeds.float() * txt_embeds.float()).sum(dim=-1).mean().item()
        return loss, {
            "loss_base": loss.item(),
            "batch_acc": acc,
            "pos_cos": pos_cos,
            "logit_scale": scale.item(),
        }


class CorLIPPULoss(nn.Module):
    """Assertion-compatible soft contrastive loss with PU false-negative suppression, text-aware soft targets, and hard negatives."""

    def __init__(
        self,
        pu_unknown_weight: float = 0.25,
        normal_compat: float = 0.25,
        hard_neg_weight: float = 0.30,
        hard_neg_margin: float = 0.15,
        soft_target_alpha: float = 0.35,
        text_soft_alpha: float = 0.0,
        text_soft_temp: float = 0.07,
        max_logit_scale: float = 100.0,
    ) -> None:
        super().__init__()
        self.pu_unknown_weight = pu_unknown_weight
        self.normal_compat = normal_compat
        self.hard_neg_weight = hard_neg_weight
        self.hard_neg_margin = hard_neg_margin
        self.soft_target_alpha = soft_target_alpha
        self.text_soft_alpha = text_soft_alpha
        self.text_soft_temp = text_soft_temp
        self.max_logit_scale = max_logit_scale

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        logit_scale: torch.Tensor,
        metas: list[dict[str, Any]],
        hard_neg_embeds: torch.Tensor | None = None,
        hard_neg_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = vis_embeds.shape[0]
        scale = clamped_scale(logit_scale, max_scale=self.max_logit_scale)
        v_norm = F.normalize(vis_embeds.float(), p=2, dim=-1, eps=1e-6)
        t_norm = F.normalize(txt_embeds.float(), p=2, dim=-1, eps=1e-6)
        sim = v_norm @ t_norm.t()

        soft_p, neg_w = build_corlip_pu_targets(
            metas,
            device=vis_embeds.device,
            pu_unknown_weight=self.pu_unknown_weight,
            normal_compat=self.normal_compat,
        )
        eye = torch.eye(bsz, device=vis_embeds.device, dtype=torch.float32)
        target_v2t = (1.0 - self.soft_target_alpha) * eye + self.soft_target_alpha * soft_p

        if self.text_soft_alpha > 0.0 and bsz > 2:
            with torch.no_grad():
                s_tt = (t_norm.detach() @ t_norm.detach().t()).float()
                # Focus only on top-k off-diagonal semantically similar reports so random negatives stay sharp
                s_tt_off = s_tt.masked_fill(eye.bool(), -1e4)
                k_top = min(8, bsz - 1)
                top_vals, top_idx = s_tt_off.topk(k_top, dim=-1)
                # Only treat neighbors above the batch 90th-percentile similarity (and > 0.5) as soft positives
                thresh = torch.quantile(s_tt_off[s_tt_off > -1e3], 0.90).clamp(min=0.50)
                valid_top = top_vals > thresh
                top_logits = torch.where(valid_top, top_vals / self.text_soft_temp, torch.full_like(top_vals, -1e4))
                top_probs = F.softmax(top_logits, dim=-1) * valid_top.float()
                has_sim = valid_top.any(dim=-1, keepdim=True).float()
                txt_soft = torch.zeros_like(s_tt)
                txt_soft.scatter_(1, top_idx, top_probs)
                # Blend into target_v2t only for rows that actually have a genuinely similar peer report
                alpha_row = self.text_soft_alpha * has_sim
                target_v2t = (1.0 - alpha_row) * target_v2t + alpha_row * txt_soft
                # Downweight false negatives for semantically similar free-text pairs
                fn_suppress = (1.0 - 0.5 * txt_soft.clamp(max=1.0)).clamp(min=0.25)
                neg_w = torch.minimum(neg_w, fn_suppress)

        target_t2v = target_v2t

        log_w = torch.log(neg_w.clamp_min(1e-4)).masked_fill((soft_p > 0) | (target_v2t > 1e-4), 0.0)
        logits_v2t = scale * sim + log_w * (1.0 - eye)
        logits_t2v = scale * sim.t() + log_w.t() * (1.0 - eye)

        loss_v2t = -(target_v2t * F.log_softmax(logits_v2t, dim=-1)).sum(dim=-1).mean()
        loss_t2v = -(target_t2v * F.log_softmax(logits_t2v, dim=-1)).sum(dim=-1).mean()
        loss_corlip = 0.5 * (loss_v2t + loss_t2v)

        loss_hn = torch.tensor(0.0, device=vis_embeds.device)
        hn_gap = 0.0
        if hard_neg_embeds is not None and hard_neg_mask is not None and hard_neg_mask.any():
            valid = hard_neg_mask.bool()
            pos_s = (v_norm[valid] * t_norm[valid]).sum(dim=-1)
            hn_norm = F.normalize(hard_neg_embeds[valid].float(), p=2, dim=-1, eps=1e-6)
            neg_s = (v_norm[valid] * hn_norm).sum(dim=-1)
            pair_logits = scale * torch.stack([pos_s, neg_s], dim=-1)
            pair_ce = F.cross_entropy(
                pair_logits, torch.zeros(pair_logits.shape[0], dtype=torch.long, device=vis_embeds.device)
            )
            hinge = F.relu(self.hard_neg_margin - (pos_s - neg_s)).mean()
            loss_hn = 0.5 * pair_ce + 2.0 * hinge
            with torch.no_grad():
                hn_gap = (pos_s - neg_s).mean().item()

        total = loss_corlip + self.hard_neg_weight * loss_hn
        with torch.no_grad():
            labels = torch.arange(bsz, device=vis_embeds.device)
            acc = (sim.argmax(dim=-1) == labels).float().mean().item()
            pos_cos = sim.diag().mean().item()

        return total, {
            "loss_corlip": loss_corlip.item(),
            "loss_hn": loss_hn.item(),
            "hn_gap": hn_gap,
            "batch_acc": acc,
            "pos_cos": pos_cos,
            "logit_scale": scale.item(),
        }


class RadDeltaLoss(nn.Module):
    """Pairwise Visual Difference (PC-CLIP), Directional Antisymmetry, and Composed Image Retrieval (CIR) loss."""

    def __init__(
        self,
        delta_margin: float = 0.15,
        cir_weight: float = 0.4,
        dir_weight: float = 0.5,
        cir_beta: float = 0.45,
        diff_tau: float = 0.1,
        max_delta_scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.delta_margin = delta_margin
        self.cir_weight = cir_weight
        self.dir_weight = dir_weight
        self.cir_beta = cir_beta
        self.diff_tau = diff_tau
        self.max_delta_scale = max_delta_scale

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        txt_ab: torch.Tensor,
        txt_ba: torch.Tensor,
        logit_scale: torch.Tensor,
        delta_keys: list[str] | None = None,
        ids_a: list[str] | None = None,
        ids_b: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = emb_a.shape[0]
        scale = clamped_scale(logit_scale).clamp(max=self.max_delta_scale)

        diff = emb_b.float() - emb_a.float()
        diff_ab = diff / (diff.pow(2).sum(dim=-1, keepdim=True) + self.diff_tau**2).sqrt()
        diff_ba = -diff_ab
        t_ab = txt_ab.float()
        t_ba = txt_ba.float()

        eye = torch.eye(bsz, device=emb_a.device, dtype=torch.float32)
        if delta_keys is not None:
            same_key = torch.zeros((bsz, bsz), dtype=torch.float32)
            for i in range(bsz):
                for j in range(bsz):
                    if i != j and delta_keys[i] == delta_keys[j]:
                        same_key[i, j] = 1.0
            fn_bias = -1e4 * same_key.to(emb_a.device)
        else:
            fn_bias = torch.zeros((bsz, bsz), device=emb_a.device, dtype=torch.float32)

        labels = torch.arange(bsz, device=emb_a.device)
        logits_ab = scale * (diff_ab @ t_ab.t()) + fn_bias
        logits_ba = scale * (diff_ba @ t_ba.t()) + fn_bias
        loss_delta_nce = 0.25 * (
            F.cross_entropy(logits_ab, labels)
            + F.cross_entropy(logits_ab.t(), labels)
            + F.cross_entropy(logits_ba, labels)
            + F.cross_entropy(logits_ba.t(), labels)
        )

        pos_ab = (diff_ab * t_ab).sum(dim=-1)
        neg_ab_rev_img = (diff_ba * t_ab).sum(dim=-1)
        neg_ab_rev_txt = (diff_ab * t_ba).sum(dim=-1)

        pos_ba = (diff_ba * t_ba).sum(dim=-1)
        neg_ba_rev_txt = (diff_ba * t_ab).sum(dim=-1)

        dir_logits_ab = scale * torch.stack([pos_ab, neg_ab_rev_img, neg_ab_rev_txt], dim=-1)
        dir_logits_ba = scale * torch.stack([pos_ba, -pos_ba, neg_ba_rev_txt], dim=-1)
        zeros = torch.zeros(bsz, dtype=torch.long, device=emb_a.device)
        loss_dir = 0.5 * (F.cross_entropy(dir_logits_ab, zeros) + F.cross_entropy(dir_logits_ba, zeros))
        loss_dir = loss_dir + (
            F.relu(self.delta_margin - (pos_ab - neg_ab_rev_txt)).mean()
            + F.relu(self.delta_margin - (pos_ba - neg_ba_rev_txt)).mean()
        )

        composed_b = F.normalize(emb_a.float() + self.cir_beta * t_ab, p=2, dim=-1, eps=1e-6)
        composed_a = F.normalize(emb_b.float() + self.cir_beta * t_ba, p=2, dim=-1, eps=1e-6)

        def _same_image_bias(emb: torch.Tensor, sample_ids: list[str] | None) -> torch.Tensor:
            detached = emb.detach().float()
            same = detached @ detached.t() > 0.999
            if sample_ids is not None and len(sample_ids) == bsz:
                id_match = torch.zeros((bsz, bsz), dtype=torch.bool)
                for i in range(bsz):
                    si = sample_ids[i]
                    if not si:
                        continue
                    for j in range(i + 1, bsz):
                        if sample_ids[j] == si:
                            id_match[i, j] = True
                            id_match[j, i] = True
                same = same | id_match.to(emb.device)
            return -1e4 * (same.float() * (1.0 - eye))

        cir_logits_b = scale * (composed_b @ emb_b.float().t()) + _same_image_bias(emb_b, ids_b)
        cir_logits_a = scale * (composed_a @ emb_a.float().t()) + _same_image_bias(emb_a, ids_a)
        loss_cir = 0.5 * (F.cross_entropy(cir_logits_b, labels) + F.cross_entropy(cir_logits_a, labels))

        total = loss_delta_nce + self.dir_weight * loss_dir + self.cir_weight * loss_cir

        with torch.no_grad():
            dir_acc = (pos_ab > neg_ab_rev_img).float().mean().item()
            txt_dir_acc = (pos_ab > neg_ab_rev_txt).float().mean().item()
            cir_r1 = (cir_logits_b.argmax(dim=-1) == labels).float().mean().item()

        return total, {
            "loss_delta_nce": loss_delta_nce.item(),
            "loss_delta_dir": loss_dir.item(),
            "loss_cir": loss_cir.item(),
            "delta_dir_acc": dir_acc,
            "delta_txt_acc": txt_dir_acc,
            "cir_batch_r1": cir_r1,
        }


class Video2DTo3DDistillLoss(nn.Module):
    """Align native 3D Video-RoPE volume embeddings with a stop-grad 2D slice-mean semantic anchor."""

    def forward(
        self,
        vol_embeds: torch.Tensor,
        slice_mean_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        v = F.normalize(vol_embeds.float(), p=2, dim=-1, eps=1e-6)
        t = F.normalize(slice_mean_embeds.detach().float(), p=2, dim=-1, eps=1e-6)
        cos = (v * t).sum(dim=-1)
        loss = (1.0 - cos).mean()
        return loss, {
            "loss_3d_distill": loss.item(),
            "cos_3d_2d": cos.mean().item(),
        }


class PathologyPrototypeLoss(nn.Module):
    """PU-masked multi-label alignment against Clipstral's own dynamically encoded text prototypes."""

    def __init__(
        self,
        max_proto_scale: float = 40.0,
        pos_weight_max: float = 4.0,
        label_smoothing: float = 0.02,
        pu_neg_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_proto_scale = max_proto_scale
        self.pos_weight_max = pos_weight_max
        self.label_smoothing = label_smoothing
        self.pu_neg_weight = float(pu_neg_weight)

    def forward(
        self,
        vis_embeds: torch.Tensor,
        proto_pos: torch.Tensor,
        proto_neg: torch.Tensor,
        logit_scale: torch.Tensor,
        metas: list[dict[str, Any]],
        *,
        ontology: str = "nih14",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if ontology in _CXR_SHARED_ONTOLOGIES or ontology in ("cxr20", "cxr24"):
            if ontology == "cxr24":
                classes: tuple[str, ...] = CXR24_CLASSES
                base_pos_w: tuple[float, ...] = CXR24_POS_WEIGHTS
            elif ontology == "cxr20":
                classes = CXR20_CLASSES
                base_pos_w = CXR20_POS_WEIGHTS
            else:
                classes = NIH14_CLASSES
                base_pos_w = NIH14_POS_WEIGHTS
            valid_onts = _CXR_SHARED_ONTOLOGIES
            metric_prefix = "proto_2d"
        elif ontology == "ct_rate_18":
            classes = CT_RATE_18_CLASSES
            base_pos_w = CT_RATE_18_POS_WEIGHTS
            valid_onts = frozenset({"ct_rate_18"})
            metric_prefix = "proto_3d"
        elif ontology == "abdomen_12":
            classes = ABD12_CLASSES
            base_pos_w = ABD12_POS_WEIGHTS
            valid_onts = frozenset({"abdomen_atlas", "abdomen_12"})
            metric_prefix = "proto_3d_abd"
        elif ontology == "mri_organ":
            classes = MRI_ORGAN_CLASSES
            base_pos_w = MRI_ORGAN_POS_WEIGHTS
            valid_onts = frozenset({"totalseg_mri", "mri_organ"})
            metric_prefix = "proto_3d_mri"
        else:
            raise ValueError(f"Unsupported prototype ontology: {ontology!r}")

        bsz = vis_embeds.shape[0]
        num_cls = len(classes)
        cls_to_idx = {name: idx for idx, name in enumerate(classes)}
        nih_n = len(NIH14_CLASSES)
        support_dev_idx = cls_to_idx.get("Support_Devices")
        is_ext_cxr = ontology in ("cxr20", "cxr24")

        targets = torch.zeros((bsz, num_cls), dtype=torch.float32)
        mask = torch.zeros((bsz, num_cls), dtype=torch.float32)

        for i, meta in enumerate(metas):
            ont = meta.get("known_ontology")
            mod = str(meta.get("modality") or "").lower()
            src = str(meta.get("source") or "").lower()

            if ontology == "abdomen_12":
                pos_labels = list(meta.get("abdomen_pos_labels") or [])
                neg_labels = list(meta.get("abdomen_neg_labels") or [])
                if not pos_labels and not neg_labels and ("abdom" not in mod and "abdomen" not in src):
                    continue
                if self.pu_neg_weight > 0.0 and (pos_labels or neg_labels):
                    mask[i, :] = self.pu_neg_weight
                for lbl in neg_labels:
                    idx = cls_to_idx.get(lbl)
                    if idx is not None:
                        mask[i, idx] = 1.0
                for lbl in pos_labels:
                    idx = cls_to_idx.get(lbl)
                    if idx is not None:
                        targets[i, idx] = 1.0
                        mask[i, idx] = 1.0
                for lbl in meta.get("uncertain_labels") or []:
                    idx = cls_to_idx.get(lbl)
                    if idx is not None:
                        mask[i, idx] = 0.0
                continue

            if ontology == "mri_organ":
                pos_labels = list(meta.get("mri_pos_labels") or [])
                neg_labels = list(meta.get("mri_neg_labels") or [])
                if not pos_labels and not neg_labels:
                    continue
                for lbl in neg_labels:
                    idx = cls_to_idx.get(lbl)
                    if idx is not None:
                        mask[i, idx] = 1.0
                for lbl in pos_labels:
                    idx = cls_to_idx.get(lbl)
                    if idx is not None:
                        targets[i, idx] = 1.0
                        mask[i, idx] = 1.0
                continue

            if ont not in valid_onts:
                continue
            pos_labels = list(meta.get("pos_labels") or [])
            neg_labels = list(meta.get("neg_labels") or [])
            if is_ext_cxr:
                pos_labels.extend(meta.get("extra_pos_labels") or [])
                neg_labels.extend(meta.get("extra_neg_labels") or [])
            is_norm = bool(meta.get("is_normal", False)) or (
                len(meta.get("pos_labels") or []) == 0 and ont in _KNOWN_NORMAL_ONTOLOGIES
            )
            explicit_normal = bool(meta.get("explicit_normal", False))

            if is_ext_cxr and ont == "nih14":
                # NIH14 only annotates the 14 NIH classes; never inject false negatives on extra concepts!
                mask[i, :nih_n] = 1.0
            elif ont == "nih14" or (is_norm and ont != "cxr14_rex") or (ont == "cxr14_rex" and explicit_normal):
                mask[i, :] = 1.0
                if is_ext_cxr and ont == "cxr14_rex" and support_dev_idx is not None:
                    # A cardiopulmonary-normal CXR may still contain pacemaker/port/wires unless explicitly negated.
                    mask[i, support_dev_idx] = self.pu_neg_weight
                    if "Support_Devices" in neg_labels:
                        mask[i, support_dev_idx] = 1.0
            else:
                if ont == "cxr14_rex" and self.pu_neg_weight > 0.0:
                    # Gentle PU negative prior on unmentioned findings prevents positive-only prototype drift
                    mask[i, :] = self.pu_neg_weight
                for lbl in neg_labels:
                    idx = cls_to_idx.get(lbl)
                    if idx is not None:
                        mask[i, idx] = 1.0

            for lbl in pos_labels:
                idx = cls_to_idx.get(lbl)
                if idx is not None:
                    targets[i, idx] = 1.0
                    mask[i, idx] = 1.0

            # Radstral v6: Explicitly ignore hedged/uncertain findings (e.g. "pericardial effusion not excluded")
            for lbl in meta.get("uncertain_labels") or []:
                idx = cls_to_idx.get(lbl)
                if idx is not None and targets[i, idx] < 0.5:
                    mask[i, idx] = 0.0

        active_entries = float(mask.sum().item())
        if active_entries <= 0.0:
            zero = vis_embeds.float().sum() * 0.0
            return zero, {f"loss_{metric_prefix}": 0.0, f"{metric_prefix}_active": 0.0}

        device = vis_embeds.device
        targets = targets.to(device)
        mask = mask.to(device)
        pos_w = torch.tensor(base_pos_w, device=device, dtype=torch.float32).clamp(min=1.0, max=self.pos_weight_max)

        scale = clamped_scale(logit_scale, max_scale=self.max_proto_scale)
        v = F.normalize(vis_embeds.float(), p=2, dim=-1, eps=1e-6)
        p_pos = F.normalize(proto_pos.float(), p=2, dim=-1, eps=1e-6)
        p_neg = F.normalize(proto_neg.float(), p=2, dim=-1, eps=1e-6)

        logits = scale * (v @ p_pos.t() - v @ p_neg.t())
        eps = self.label_smoothing
        smooth_targets = targets * (1.0 - eps) + 0.5 * eps if eps > 0.0 else targets
        raw_bce = F.binary_cross_entropy_with_logits(logits, smooth_targets, reduction="none")

        entry_weights = mask * torch.where(targets > 0.5, pos_w.unsqueeze(0), torch.ones_like(targets))
        loss = (raw_bce * entry_weights).sum() / entry_weights.sum().clamp_min(1.0)

        with torch.no_grad():
            pos_mask = (mask > 0.5) & (targets > 0.5)
            pos_rate = float((logits[pos_mask] > 0.0).float().mean().item()) if pos_mask.any() else 0.0

        return loss, {
            f"loss_{metric_prefix}": loss.item(),
            f"{metric_prefix}_active": active_entries / float(bsz * num_cls),
            f"{metric_prefix}_pos_recall": pos_rate,
        }


def _row_zscore_offdiag(mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    n_off = float(mat.shape[0] - 1)
    row_mean = mat.masked_fill(eye, 0.0).sum(dim=-1, keepdim=True) / n_off
    diff_sq = (mat - row_mean).masked_fill(eye, 0.0).pow(2).sum(dim=-1, keepdim=True)
    row_std = (diff_sq / n_off).sqrt().clamp_min(1e-4)
    return (mat - row_mean) / row_std


def _build_tuple_jaccard_matrix(metas: list[dict[str, Any]], device: torch.device) -> torch.Tensor:
    """Compute pairwise Jaccard similarity over dense clinical finding tuples (entity|lat|zone|size)."""
    bsz = len(metas)
    vocab: dict[str, int] = {}
    sets: list[list[str]] = []
    for m in metas:
        tups = [str(x) for x in (m.get("finding_tuples") or []) if x]
        sets.append(tups)
        for t in tups:
            if t not in vocab:
                vocab[t] = len(vocab)
    if not vocab:
        return torch.zeros((bsz, bsz), device=device, dtype=torch.float32)
    mat = torch.zeros((bsz, len(vocab)), dtype=torch.float32)
    for i, tups in enumerate(sets):
        for t in tups:
            mat[i, vocab[t]] = 1.0
    inter = mat @ mat.t()
    counts = mat.sum(dim=-1)
    union = counts.unsqueeze(1) + counts.unsqueeze(0) - inter
    jacc = inter / union.clamp_min(1.0)
    return jacc.to(device)


class GeometricAlignmentLoss(nn.Module):
    """Text-guided image-space geometry alignment: RankCLIP listwise KL, Diff-Isometry, Symmetric KoLeo, and ModGap."""

    def __init__(
        self,
        rankclip_weight: float = 0.0,
        rankclip_temp: float = 0.07,
        rankclip_target_temp: float = 0.35,
        rankclip_label_blend: float = 0.25,
        rankclip_teacher_blend: float = 0.0,
        rankclip_tuple_blend: float = 0.0,
        diff_iso_weight: float = 0.0,
        koleo_weight: float = 0.0,
        koleo_txt_weight: float = 0.0,
        modgap_weight: float = 0.0,
        domain_scoped: bool = False,
    ) -> None:
        super().__init__()
        self.rankclip_weight = float(rankclip_weight)
        self.rankclip_temp = float(rankclip_temp)
        self.rankclip_target_temp = float(rankclip_target_temp)
        self.rankclip_label_blend = float(rankclip_label_blend)
        self.rankclip_teacher_blend = float(rankclip_teacher_blend)
        self.rankclip_tuple_blend = float(rankclip_tuple_blend)
        self.diff_iso_weight = float(diff_iso_weight)
        self.koleo_weight = float(koleo_weight)
        self.koleo_txt_weight = float(koleo_txt_weight)
        self.modgap_weight = float(modgap_weight)
        self.domain_scoped = bool(domain_scoped)

    @property
    def enabled(self) -> bool:
        return (
            self.rankclip_weight > 0.0
            or self.diff_iso_weight > 0.0
            or self.koleo_weight > 0.0
            or self.koleo_txt_weight > 0.0
            or self.modgap_weight > 0.0
        )

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        metas: list[dict[str, Any]] | None = None,
        *,
        teacher_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = vis_embeds.device
        zero = vis_embeds.float().sum() * 0.0
        if not self.enabled:
            return zero, {}

        # Radstral v6 (R2 fix): Domain-scope medical geometry losses to exclude coco_replay rows
        if self.domain_scoped and metas is not None and len(metas) == vis_embeds.shape[0]:
            keep_idx = [i for i, m in enumerate(metas) if not m.get("is_replay", False)]
            if len(keep_idx) < 3:
                return zero, {}
            if len(keep_idx) < len(metas):
                idx_t = torch.tensor(keep_idx, device=device, dtype=torch.long)
                vis_embeds = vis_embeds.index_select(0, idx_t)
                txt_embeds = txt_embeds.index_select(0, idx_t)
                metas = [metas[i] for i in keep_idx]
                if teacher_embeds is not None and teacher_embeds.shape[0] >= len(keep_idx):
                    teacher_embeds = teacher_embeds.index_select(0, idx_t)

        bsz = vis_embeds.shape[0]
        if bsz < 3:
            return zero, {}

        v = F.normalize(vis_embeds.float(), p=2, dim=-1, eps=1e-6)
        t = F.normalize(txt_embeds.float(), p=2, dim=-1, eps=1e-6)
        eye = torch.eye(bsz, device=device, dtype=torch.bool)
        off_mask = ~eye

        total = zero
        metrics: dict[str, float] = {}

        if self.rankclip_weight > 0.0 or self.koleo_weight > 0.0:
            s_ii = v @ v.t()
            with torch.no_grad():
                metrics["aniso_img"] = float(s_ii[off_mask].mean().item())

        if self.rankclip_weight > 0.0:
            with torch.no_grad():
                s_tt = (t.detach() @ t.detach().t()).float()
                target_score = _row_zscore_offdiag(s_tt, eye)

                if self.rankclip_teacher_blend > 0.0 and teacher_embeds is not None and teacher_embeds.shape[0] == bsz:
                    t_ref = F.normalize(
                        teacher_embeds.detach().to(device=device, dtype=torch.float32), p=2, dim=-1, eps=1e-6
                    )
                    s_ref = t_ref @ t_ref.t()
                    ref_z = _row_zscore_offdiag(s_ref, eye)
                    w_ref = self.rankclip_teacher_blend
                    target_score = (1.0 - w_ref) * target_score + w_ref * ref_z

                if self.rankclip_label_blend > 0.0 and metas is not None and len(metas) == bsz:
                    n_off = float(bsz - 1)
                    soft_p, _ = build_corlip_pu_targets(
                        metas, device=device, pu_unknown_weight=0.25, normal_compat=0.15
                    )
                    clin_off = soft_p.masked_fill(eye, 0.0)
                    has_clin = clin_off.sum(dim=-1, keepdim=True) > 1e-4
                    c_mean = clin_off.sum(dim=-1, keepdim=True) / n_off
                    c_std = (
                        ((clin_off - c_mean).masked_fill(eye, 0.0).pow(2).sum(dim=-1, keepdim=True) / n_off)
                        .sqrt()
                        .clamp_min(1e-4)
                    )
                    clin_z = torch.where(has_clin, (clin_off - c_mean) / c_std, torch.zeros_like(clin_off))
                    target_score = target_score + self.rankclip_label_blend * clin_z

                # Radstral v6 (Pillar 1): Dense clinical tuple Jaccard (entity+laterality+zone+size)
                if self.rankclip_tuple_blend > 0.0 and metas is not None and len(metas) == bsz:
                    n_off = float(bsz - 1)
                    tup_jacc = _build_tuple_jaccard_matrix(metas, device=device).masked_fill(eye, 0.0)
                    has_tup = tup_jacc.sum(dim=-1, keepdim=True) > 1e-4
                    t_mean = tup_jacc.sum(dim=-1, keepdim=True) / n_off
                    t_std = (
                        ((tup_jacc - t_mean).masked_fill(eye, 0.0).pow(2).sum(dim=-1, keepdim=True) / n_off)
                        .sqrt()
                        .clamp_min(1e-4)
                    )
                    tup_z = torch.where(has_tup, (tup_jacc - t_mean) / t_std, torch.zeros_like(tup_jacc))
                    target_score = target_score + self.rankclip_tuple_blend * tup_z

                target_logits = (target_score / self.rankclip_target_temp).masked_fill(eye, -1e9)
                p_target = F.softmax(target_logits, dim=-1)

            pred_logits = (s_ii / self.rankclip_temp).masked_fill(eye, -1e9)
            log_p_pred = F.log_softmax(pred_logits, dim=-1)
            log_p_target = F.log_softmax(target_logits, dim=-1)
            loss_rank = (p_target * (log_p_target - log_p_pred)).masked_fill(eye, 0.0).sum(dim=-1).mean()
            total = total + self.rankclip_weight * loss_rank
            metrics["loss_rankclip"] = float(loss_rank.item())

        if self.diff_iso_weight > 0.0:
            n_shifts = min(4, bsz - 1)
            shifts = torch.randperm(bsz - 1, device=device)[:n_shifts] + 1
            iso_terms = []
            t_det = t.detach()
            for sh in shifts.tolist():
                v_rot = torch.roll(v, shifts=sh, dims=0)
                t_rot = torch.roll(t_det, shifts=sh, dims=0)
                dv = v_rot - v
                dt = t_rot - t_det
                dt_norm = dt.norm(dim=-1, keepdim=True)
                valid = (dt_norm.squeeze(-1) > 0.15) & (dv.norm(dim=-1) > 1e-4)
                if valid.any():
                    dv_u = F.normalize(dv[valid], p=2, dim=-1, eps=1e-6)
                    dt_u = F.normalize(dt[valid], p=2, dim=-1, eps=1e-6)
                    iso_terms.append((1.0 - (dv_u * dt_u).sum(dim=-1)).mean())
            if iso_terms:
                loss_diff = torch.stack(iso_terms).mean()
                total = total + self.diff_iso_weight * loss_diff
                metrics["loss_diff_iso"] = float(loss_diff.item())
                metrics["diff_iso_cos"] = float(1.0 - loss_diff.item())

        if self.koleo_weight > 0.0:
            sq_dist = (2.0 - 2.0 * s_ii.clamp(max=1.0)).clamp(min=0.0)
            sq_dist = sq_dist.masked_fill(eye, 1e4)
            min_dist = sq_dist.min(dim=-1).values.clamp(min=1e-8).sqrt()
            loss_koleo = -torch.log(min_dist + 1e-6).mean()
            total = total + self.koleo_weight * loss_koleo
            metrics["loss_koleo"] = float(loss_koleo.item())

        if self.koleo_txt_weight > 0.0:
            # Radstral v6 (R1 fix): Symmetric text-side KoLeo uniformity reduces T2I hubness!
            s_tt_grad = t @ t.t()
            sq_dist_t = (2.0 - 2.0 * s_tt_grad.clamp(max=1.0)).clamp(min=0.0)
            sq_dist_t = sq_dist_t.masked_fill(eye, 1e4)
            min_dist_t = sq_dist_t.min(dim=-1).values.clamp(min=1e-8).sqrt()
            loss_koleo_txt = -torch.log(min_dist_t + 1e-6).mean()
            total = total + self.koleo_txt_weight * loss_koleo_txt
            metrics["loss_koleo_txt"] = float(loss_koleo_txt.item())

        if self.modgap_weight > 0.0:
            v_mean = v.mean(dim=0)
            t_mean = t.detach().mean(dim=0)
            centroid_gap = (v_mean - t_mean).pow(2).sum()
            atp = (1.0 - (v * t.detach()).sum(dim=-1)).mean()
            loss_gap = centroid_gap + 0.25 * atp
            total = total + self.modgap_weight * loss_gap
            metrics["loss_modgap"] = float(loss_gap.item())
            metrics["modgap_l2"] = float(centroid_gap.detach().sqrt().item())

        return total, metrics


class SigLIPHybridLoss(nn.Module):
    """PU-aware pairwise Sigmoid Contrastive Loss (SigLIP) complementary to InfoNCE/CorLIP-PU."""

    def __init__(
        self,
        scale: float = 20.0,
        bias: float = -7.0,
        pu_unknown_weight: float = 0.25,
        normal_compat: float = 0.25,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        self.bias = float(bias)
        self.pu_unknown_weight = float(pu_unknown_weight)
        self.normal_compat = float(normal_compat)

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        metas: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = vis_embeds.shape[0]
        device = vis_embeds.device
        v = F.normalize(vis_embeds.float(), p=2, dim=-1, eps=1e-6)
        t = F.normalize(txt_embeds.float(), p=2, dim=-1, eps=1e-6)
        logits = self.scale * (v @ t.t()) + self.bias

        eye = torch.eye(bsz, device=device, dtype=torch.float32)
        labels = 2.0 * eye - 1.0  # +1 on diagonal, -1 off-diagonal

        _, neg_w = build_corlip_pu_targets(
            metas,
            device=device,
            pu_unknown_weight=self.pu_unknown_weight,
            normal_compat=self.normal_compat,
        )
        pair_w = eye + (1.0 - eye) * neg_w
        raw = -F.logsigmoid(labels * logits)
        loss = (raw * pair_w).sum() / float(bsz)
        return loss, {"loss_siglip": float(loss.item())}


class BaseAnchorDistillationLoss(nn.Module):
    """Offline frozen Base Clipstral anchor distillation on natural-image replay rows (fixes R2 Flickr8k)."""

    def forward(
        self,
        vis_embeds: torch.Tensor,
        txt_embeds: torch.Tensor,
        base_vis: torch.Tensor,
        base_txt: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid = anchor_mask.bool()
        if not valid.any():
            zero = vis_embeds.float().sum() * 0.0
            return zero, {"loss_base_anchor": 0.0}
        v = F.normalize(vis_embeds[valid].float(), p=2, dim=-1, eps=1e-6)
        t = F.normalize(txt_embeds[valid].float(), p=2, dim=-1, eps=1e-6)
        bv = F.normalize(base_vis[valid].detach().float(), p=2, dim=-1, eps=1e-6)
        bt = F.normalize(base_txt[valid].detach().float(), p=2, dim=-1, eps=1e-6)
        cos_v = (v * bv).sum(dim=-1)
        cos_t = (t * bt).sum(dim=-1)
        loss = 0.5 * ((1.0 - cos_v).mean() + (1.0 - cos_t).mean())
        return loss, {
            "loss_base_anchor": float(loss.item()),
            "anchor_vis_cos": float(cos_v.detach().mean().item()),
            "anchor_txt_cos": float(cos_t.detach().mean().item()),
        }


# --- Radstral v6 (Pillar 2): Multi-Modal Native 20x20 Spatial Grounding & Anti-Sink ---

SEG_CONCEPT_PROMPTS: dict[str, dict[str, str]] = {
    # ChestX-Det & SIIM CXR pathologies
    "atelectasis": {
        "en": "atelectasis on chest X-ray",
        "pl": "niedodma płuca na RTG klatki piersiowej",
        "es": "atelectasia en radiografía de tórax",
    },
    "calcification": {
        "en": "pulmonary or vascular calcification on chest X-ray",
        "pl": "zwapnienie płucne lub naczyniowe na RTG",
        "es": "calcificación pulmonar o vascular en radiografía",
    },
    "cardiomegaly": {
        "en": "cardiomegaly, enlarged cardiac silhouette on chest X-ray",
        "pl": "kardiomegalia, powiększona sylwetka serca na RTG",
        "es": "cardiomegalia, silueta cardíaca agrandada en radiografía",
    },
    "consolidation": {
        "en": "lung consolidation on chest X-ray",
        "pl": "konsolidacja miąższu płucnego na RTG",
        "es": "consolidación pulmonar en radiografía de tórax",
    },
    "diffuse_nodule": {
        "en": "diffuse pulmonary nodules on chest X-ray",
        "pl": "rozsiane guzki płucne na RTG",
        "es": "nódulos pulmonares difusos en radiografía",
    },
    "effusion": {
        "en": "pleural effusion on chest X-ray",
        "pl": "płyn w jamie opłucnej na RTG",
        "es": "derrame pleural en radiografía de tórax",
    },
    "emphysema": {
        "en": "pulmonary emphysema on chest X-ray",
        "pl": "rozedma płuc na RTG klatki piersiowej",
        "es": "enfisema pulmonar en radiografía de tórax",
    },
    "fibrosis": {
        "en": "pulmonary fibrosis on chest X-ray",
        "pl": "włóknienie płuc na RTG klatki piersiowej",
        "es": "fibrosis pulmonar en radiografía de tórax",
    },
    "fracture": {
        "en": "rib or bone fracture on chest X-ray",
        "pl": "złamanie żebra lub kości na RTG",
        "es": "fractura costal u ósea en radiografía",
    },
    "mass": {
        "en": "lung mass on chest X-ray",
        "pl": "guz płuca na RTG klatki piersiowej",
        "es": "masa pulmonar en radiografía de tórax",
    },
    "nodule": {
        "en": "pulmonary nodule on chest X-ray",
        "pl": "guzek płucny na RTG klatki piersiowej",
        "es": "nódulo pulmonar en radiografía de tórax",
    },
    "pleural_thickening": {
        "en": "pleural thickening on chest X-ray",
        "pl": "zgrubienie opłucnej na RTG",
        "es": "engrosamiento pleural en radiografía",
    },
    "pneumothorax": {
        "en": "pneumothorax on chest X-ray",
        "pl": "odma opłucnowa na RTG klatki piersiowej",
        "es": "neumotórax en radiografía de tórax",
    },
    # AMOS22 CT & MRI abdominal organs
    "spleen": {
        "en": "spleen on abdominal CT or MRI",
        "pl": "śledziona w badaniu TK lub MRI jamy brzusznej",
        "es": "bazo en TC o RM abdominal",
    },
    "right_kidney": {
        "en": "right kidney on abdominal CT or MRI",
        "pl": "prawa nerka w badaniu TK lub MRI jamy brzusznej",
        "es": "riñón derecho en TC o RM abdominal",
    },
    "left_kidney": {
        "en": "left kidney on abdominal CT or MRI",
        "pl": "lewa nerka w badaniu TK lub MRI jamy brzusznej",
        "es": "riñón izquierdo en TC o RM abdominal",
    },
    "gallbladder": {
        "en": "gallbladder on abdominal CT or MRI",
        "pl": "pęcherzyk żółciowy w badaniu TK lub MRI",
        "es": "vesícula biliar en TC o RM abdominal",
    },
    "esophagus": {"en": "esophagus on CT or MRI", "pl": "przełyk w badaniu TK lub MRI", "es": "esófago en TC o RM"},
    "liver": {
        "en": "liver on abdominal CT or MRI",
        "pl": "wątroba w badaniu TK lub MRI jamy brzusznej",
        "es": "hígado en TC o RM abdominal",
    },
    "stomach": {
        "en": "stomach on abdominal CT or MRI",
        "pl": "żołądek w badaniu TK lub MRI jamy brzusznej",
        "es": "estómago en TC o RM abdominal",
    },
    "aorta": {
        "en": "abdominal aorta on CT or MRI",
        "pl": "aorta brzuszna w badaniu TK lub MRI",
        "es": "aorta abdominal en TC o RM",
    },
    "inferior_vena_cava": {
        "en": "inferior vena cava on abdominal CT or MRI",
        "pl": "żyła główna dolna w badaniu TK lub MRI",
        "es": "vena cava inferior en TC o RM",
    },
    "pancreas": {
        "en": "pancreas on abdominal CT or MRI",
        "pl": "trzustka w badaniu TK lub MRI jamy brzusznej",
        "es": "páncreas en TC o RM abdominal",
    },
    "right_adrenal": {
        "en": "right adrenal gland on abdominal CT or MRI",
        "pl": "prawe nadnercze w badaniu TK lub MRI",
        "es": "glándula suprarrenal derecha en TC o RM",
    },
    "left_adrenal": {
        "en": "left adrenal gland on abdominal CT or MRI",
        "pl": "lewe nadnercze w badaniu TK lub MRI",
        "es": "glándula suprarrenal izquierda en TC o RM",
    },
    "duodenum": {
        "en": "duodenum on abdominal CT or MRI",
        "pl": "dwunastnica w badaniu TK lub MRI",
        "es": "duodeno en TC o RM abdominal",
    },
    "urinary_bladder": {
        "en": "urinary bladder on pelvic CT or MRI",
        "pl": "pęcherz moczowy w badaniu TK lub MRI",
        "es": "vejiga urinaria en TC o RM",
    },
    # UMIE CT (KiTS23, Brain ICH, Lungs) & Open Multi-Modal (Brain MRI Tumor, Kvasir Endoscopy)
    "kidney": {
        "en": "kidney parenchyma on abdominal CT",
        "pl": "miąższ nerki w badaniu TK jamy brzusznej",
        "es": "parénquima renal en TC abdominal",
    },
    "kidney_tumor": {
        "en": "renal mass or kidney tumor on abdominal CT",
        "pl": "guz nerki w badaniu TK jamy brzusznej",
        "es": "tumor o masa renal en TC abdominal",
    },
    "kidney_cyst": {
        "en": "renal cyst on abdominal CT",
        "pl": "torbiel nerki w badaniu TK jamy brzusznej",
        "es": "quiste renal en TC abdominal",
    },
    "intracranial_hemorrhage": {
        "en": "intracranial hemorrhage or brain bleed on head CT",
        "pl": "krwawienie śródczaszkowe w badaniu TK głowy",
        "es": "hemorragia intracraneal en TC craneal",
    },
    "lung_parenchyma": {
        "en": "lung parenchyma on chest CT",
        "pl": "miąższ płucny w badaniu TK klatki piersiowej",
        "es": "parénquima pulmonar en TC torácica",
    },
    "brain_tumor": {
        "en": "brain tumor or intracranial neoplasm on brain MRI",
        "pl": "guz mózgu w badaniu MRI głowy",
        "es": "tumor cerebral en resonancia magnética",
    },
    "gastrointestinal_polyp": {
        "en": "gastrointestinal polyp on endoscopy",
        "pl": "polip przewodu pokarmowego w endoskopii",
        "es": "pólipo gastrointestinal en endoscopia",
    },
    # Lung fields & CXR airspace findings
    "left_lung": {
        "en": "left lung field on chest X-ray",
        "pl": "lewe pole płucne na RTG klatki piersiowej",
        "es": "campo pulmonar izquierdo en radiografía de tórax",
    },
    "right_lung": {
        "en": "right lung field on chest X-ray",
        "pl": "prawe pole płucne na RTG klatki piersiowej",
        "es": "campo pulmonar derecho en radiografía de tórax",
    },
    "infiltration": {
        "en": "pulmonary infiltration on chest radiograph",
        "pl": "naciek płucny na RTG klatki piersiowej",
        "es": "infiltración pulmonar en radiografía de tórax",
    },
    "pneumonia": {
        "en": "pneumonia airspace opacity on chest radiograph",
        "pl": "zapalenie płuc na RTG klatki piersiowej",
        "es": "neumonía en radiografía de tórax",
    },
}


def sample_seg_concept_prompts(
    concepts: list[str],
    rng: random.Random | None = None,
    *,
    multilingual_prob: float = 0.25,
) -> list[str]:
    """Sample randomized EN/PL/ES text prompts for a list of spatial segmentation concepts."""
    picker = rng if rng is not None else random
    prompts: list[str] = []
    for c in concepts:
        entry = SEG_CONCEPT_PROMPTS.get(c)
        lang = (
            picker.choice(("pl", "es")) if (multilingual_prob > 0.0 and picker.random() < multilingual_prob) else "en"
        )
        desc = entry.get(lang, entry["en"]) if entry is not None else c.replace("_", " ")
        if lang == "pl":
            prompts.append(f"Obraz medyczny uwidaczniający: {desc}.")
        elif lang == "es":
            prompts.append(f"Imagen médica que muestra {desc}.")
        else:
            prompts.append(f"Medical image showing {desc}.")
    return prompts


def compute_anti_sink_border_loss(
    h_norm: torch.Tensor,
    gh: int,
    gw: int,
    *,
    norm_delta: float = 0.15,
    soft_tau: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Prevent ViT border/corner sink tokens from dominating Clipstral's amax pooling (fixes R3)."""
    bsz, n_tok, _ = h_norm.shape
    device = h_norm.device
    if gh < 3 or gw < 3 or gh * gw != n_tok:
        zero = h_norm.float().sum() * 0.0
        return zero, {"loss_anti_sink": 0.0, "border_amax_frac": 0.0}

    h_f = h_norm.float()
    rows = torch.arange(gh, device=device).view(gh, 1).expand(gh, gw)
    cols = torch.arange(gw, device=device).view(1, gw).expand(gh, gw)
    border_mask = ((rows == 0) | (rows == gh - 1) | (cols == 0) | (cols == gw - 1)).reshape(-1)
    interior_mask = ~border_mask
    unif_border_frac = float(border_mask.float().mean().item())  # 76/400 = 0.19 on 20x20

    # 1) Border L2 norm must not exceed interior mean norm + norm_delta
    tok_norms = h_f.norm(dim=-1)  # (B, L)
    max_border_norm = tok_norms[:, border_mask].max(dim=-1).values
    mean_interior_norm = tok_norms[:, interior_mask].mean(dim=-1)
    loss_norm = F.relu(max_border_norm - mean_interior_norm - norm_delta).pow(2).mean()

    # 2) Differentiable soft-amax border share must not exceed uniform border area fraction
    soft_weights = F.softmax(h_f / soft_tau, dim=1)  # (B, L, D)
    soft_border_frac = soft_weights[:, border_mask, :].sum(dim=1).mean()
    loss_frac = F.relu(soft_border_frac - unif_border_frac).pow(2)

    loss = loss_norm + 2.0 * loss_frac
    with torch.no_grad():
        hard_argmax = h_f.argmax(dim=1)  # (B, D)
        hard_border_frac = float(border_mask[hard_argmax].float().mean().item())
    return loss, {
        "loss_anti_sink": float(loss.item()),
        "border_amax_frac": hard_border_frac,
    }


class SpatialGroundingLoss(nn.Module):
    """Multi-modal native 20x20 patch-to-text grounding + counterfactual amax attribution + anti-sink regularization."""

    def __init__(
        self,
        patch_weight: float = 0.18,
        cf_amax_weight: float = 0.12,
        global_weight: float = 0.08,
        anti_sink_weight: float = 0.05,
        patch_scale: float = 15.0,
        patch_bias: float = -2.5,
        global_scale: float = 20.0,
        global_bias: float = -4.5,
        cf_margin: float = 0.16,
    ) -> None:
        super().__init__()
        self.patch_weight = float(patch_weight)
        self.cf_amax_weight = float(cf_amax_weight)
        self.global_weight = float(global_weight)
        self.anti_sink_weight = float(anti_sink_weight)
        self.patch_scale = float(patch_scale)
        self.patch_bias = float(patch_bias)
        self.global_scale = float(global_scale)
        self.global_bias = float(global_bias)
        self.cf_margin = float(cf_margin)

    def forward(
        self,
        g_emb: torch.Tensor,
        h_norm: torch.Tensor,
        p_emb: torch.Tensor,
        visual_proj_weight: torch.Tensor,
        concept_embeds: torch.Tensor,
        concept_names: list[str],
        batch_items: list[dict[str, Any]],
        gh: int,
        gw: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = g_emb.device
        bsz, n_tok, _ = p_emb.shape
        n_cls = len(concept_names)
        zero = g_emb.float().sum() * 0.0
        if bsz == 0 or n_cls == 0:
            return zero, {}

        c_to_idx = {name: i for i, name in enumerate(concept_names)}
        # Build PU-safe annotation tensors: annot_mask[b, c] = 1 iff concept c was explicitly annotated (pos or neg) for image b
        labels = torch.zeros((bsz, n_cls), dtype=torch.float32)
        annot_mask = torch.zeros((bsz, n_cls), dtype=torch.bool)
        masks_flat = torch.zeros((bsz, n_cls, n_tok), dtype=torch.float32)

        for b, item in enumerate(batch_items):
            for c_neg in item.get("neg_concepts") or []:
                ci = c_to_idx.get(c_neg)
                if ci is not None:
                    annot_mask[b, ci] = True
            for c_pos, m_arr in (item.get("pos_masks") or {}).items():
                ci = c_to_idx.get(c_pos)
                if ci is None:
                    continue
                m_t = torch.as_tensor(m_arr, dtype=torch.float32)
                if m_t.shape != (gh, gw):
                    m_t = F.interpolate(
                        m_t.unsqueeze(0).unsqueeze(0), size=(gh, gw), mode="bilinear", align_corners=False
                    )[0, 0]
                m_flat_i = m_t.reshape(-1)
                if float(m_flat_i.max().item()) > 0.05:
                    labels[b, ci] = 1.0
                    annot_mask[b, ci] = True
                    masks_flat[b, ci] = (m_flat_i > 0.05).float()

        labels = labels.to(device)
        annot_mask = annot_mask.to(device)
        masks_flat = masks_flat.to(device)

        g_f = F.normalize(g_emb.float(), p=2, dim=-1, eps=1e-6)
        p_f = F.normalize(p_emb.float(), p=2, dim=-1, eps=1e-6)
        t_f = F.normalize(concept_embeds.float(), p=2, dim=-1, eps=1e-6)

        total = zero
        metrics: dict[str, float] = {}

        # 1) Global PU-safe multi-label alignment on annotated concepts
        g_sim = g_f @ t_f.t()  # (B, C)
        if self.global_weight > 0.0 and annot_mask.any():
            g_logits = self.global_scale * g_sim + self.global_bias
            pos_w = torch.where(labels > 0.5, torch.full_like(labels, 3.0), torch.ones_like(labels))
            raw_g = F.binary_cross_entropy_with_logits(g_logits, labels, reduction="none")
            loss_g = (raw_g[annot_mask] * pos_w[annot_mask]).sum() / pos_w[annot_mask].sum().clamp_min(1.0)
            total = total + self.global_weight * loss_g
            metrics["loss_seg_global"] = float(loss_g.item())

        pos_pairs = annot_mask & (labels > 0.5) & (masks_flat.sum(dim=-1) > 0.5)
        neg_pairs = annot_mask & (labels < 0.5)

        # 2) Dense 20x20 Patch-to-Text Grounding (BCE + SoftDice on positives + top-k suppression on negatives)
        if self.patch_weight > 0.0:
            p_sim = torch.einsum("bld,cd->bcl", p_f, t_f)  # (B, C, L)
            p_logits = self.patch_scale * p_sim + self.patch_bias
            patch_terms = []
            if pos_pairs.any():
                sel_logits = p_logits[pos_pairs]  # (K, L)
                sel_targets = masks_flat[pos_pairs]  # (K, L)
                n_pos = sel_targets.sum(dim=-1, keepdim=True).clamp(min=1.0)
                pw = ((float(n_tok) - n_pos) / n_pos).clamp(1.0, 15.0)
                bce_p = F.binary_cross_entropy_with_logits(sel_logits, sel_targets, pos_weight=pw)
                probs = torch.sigmoid(sel_logits)
                inter = (probs * sel_targets).sum(dim=-1)
                dice = (2.0 * inter + 1.0) / (probs.sum(dim=-1) + sel_targets.sum(dim=-1) + 1.0)
                dice_loss = (1.0 - dice).mean()
                patch_terms.append(0.5 * bce_p + 0.5 * dice_loss)
                metrics["seg_patch_dice"] = float(dice.detach().mean().item())
            if neg_pairs.any():
                k_neg = min(12, n_tok)
                neg_topk = torch.topk(p_logits[neg_pairs], k=k_neg, dim=-1).values
                neg_bce = F.binary_cross_entropy_with_logits(neg_topk, torch.zeros_like(neg_topk))
                patch_terms.append(0.25 * neg_bce)
            if patch_terms:
                loss_patch = sum(patch_terms)
                total = total + self.patch_weight * loss_patch
                metrics["loss_seg_patch"] = float(loss_patch.item())

        # 3) Counterfactual amax-Attribution Margin + Masked-Region RoI Alignment
        if self.cf_amax_weight > 0.0 and pos_pairs.any():
            pos_indices = torch.nonzero(pos_pairs, as_tuple=False)
            b_idx = pos_indices[:, 0]
            c_idx = pos_indices[:, 1]
            m_sel = masks_flat[b_idx, c_idx] > 0.5  # (K, L)
            m_cnt = m_sel.sum(dim=-1)
            valid_cf = (m_cnt > 0) & (m_cnt < n_tok - 5)
            if valid_cf.any():
                b_v = b_idx[valid_cf]
                c_v = c_idx[valid_cf]
                m_v = m_sel[valid_cf]
                h_v = h_norm.float()[b_v]  # (Kv, L, vision_dim)
                t_v = t_f[c_v]  # (Kv, D)

                h_out = h_v.masked_fill(m_v.unsqueeze(-1), -1e4).amax(dim=1)
                h_in = h_v.masked_fill(~m_v.unsqueeze(-1), -1e4).amax(dim=1)
                w_proj = visual_proj_weight.float()
                v_out = F.normalize(F.linear(h_out, w_proj), p=2, dim=-1, eps=1e-6)
                v_in = F.normalize(F.linear(h_in, w_proj), p=2, dim=-1, eps=1e-6)

                sim_full = g_sim[b_v, c_v]
                sim_out = (v_out * t_v).sum(dim=-1)
                sim_in = (v_in * t_v).sum(dim=-1)

                l_margin = F.softplus(8.0 * (self.cf_margin - (sim_full - sim_out))).mean() / 8.0
                l_roi = F.relu(0.30 - sim_in).mean()
                loss_cf = l_margin + 0.5 * l_roi
                total = total + self.cf_amax_weight * loss_cf
                metrics["loss_seg_cf"] = float(loss_cf.item())
                metrics["seg_cf_drop"] = float((sim_full - sim_out).detach().mean().item())

        # 4) Anti-Sink Border Regularizer
        if self.anti_sink_weight > 0.0:
            l_sink, m_sink = compute_anti_sink_border_loss(h_norm, gh, gw)
            total = total + self.anti_sink_weight * l_sink
            metrics.update(m_sink)

        return total, metrics
