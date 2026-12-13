"""CPU unit tests for Radstral v6 losses, dense tuple targets, base anchor, and spatial grounding."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from halo.configs.multimodal_embedding import MultimodalEmbeddingConfig
from halo.trainers.multimodal_embedding.datasets import (
    SpatialMask2DDataset,
    _pick_2d_or_3d_text,
    compute_3d_sample_weights,
    compute_seg_sample_weights,
)
from halo.trainers.multimodal_embedding.losses import (
    ABD12_CLASSES,
    CXR24_CLASSES,
    MRI_ORGAN_CLASSES,
    BaseAnchorDistillationLoss,
    GeometricAlignmentLoss,
    PathologyPrototypeLoss,
    SpatialGroundingLoss,
    compute_anti_sink_border_loss,
    sample_prototype_prompts,
    sample_seg_concept_prompts,
)


def test_v6_cxr24_abd12_mri_prototypes_and_uncertain_masking() -> None:
    loss_proto = PathologyPrototypeLoss(pos_weight_max=4.0, pu_neg_weight=0.05)
    scale = torch.tensor(float(np.log(20.0)))
    vis = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)

    # CXR-24 with uncertain_labels ignored
    p_pos, p_neg = sample_prototype_prompts("cxr24", rng=random.Random(0), multilingual_prob=0.5)
    assert len(p_pos) == len(CXR24_CLASSES) == 24
    assert len(p_neg) == 24
    proto_p = torch.nn.functional.normalize(torch.randn(24, 32), dim=-1)
    proto_n = torch.nn.functional.normalize(torch.randn(24, 32), dim=-1)
    metas = [
        {
            "known_ontology": "cxr14_rex",
            "pos_labels": ["Cardiomegaly"],
            "neg_labels": ["Effusion"],
            "extra_pos_labels": ["Support_Devices", "Hiatal_Hernia"],
            "extra_neg_labels": ["Scoliosis"],
            "uncertain_labels": ["Pericardial_Effusion"],
        },
        {"known_ontology": "nih14", "pos_labels": [], "neg_labels": [], "is_normal": True},
        {"known_ontology": "coco_replay", "pos_labels": [], "neg_labels": []},
        {"known_ontology": "cxr14_rex", "pos_labels": [], "neg_labels": [], "explicit_normal": True},
    ]
    l24, m24 = loss_proto(vis, proto_p, proto_n, scale, metas, ontology="cxr24")
    assert torch.isfinite(l24) and l24.item() > 0.0
    assert m24["proto_2d_active"] > 0.0

    # Abdomen-12 and MRI-Organ
    pa, na = sample_prototype_prompts("abdomen_12", rng=random.Random(1), multilingual_prob=0.5)
    pm, nm = sample_prototype_prompts("mri_organ", rng=random.Random(2), multilingual_prob=0.5)
    assert len(pa) == len(ABD12_CLASSES) == 12 and len(na) == 12
    assert len(pm) == len(MRI_ORGAN_CLASSES) == 8 and len(nm) == 8

    metas_3d = [
        {"abdomen_pos_labels": ["Hepatic_Lesion"], "abdomen_neg_labels": ["Splenomegaly"], "modality": "abdomen_ct"},
        {"mri_pos_labels": ["Liver", "Spleen"], "mri_neg_labels": ["Pancreas"], "modality": "mri"},
        {"known_ontology": "ct_rate_18", "pos_labels": ["Lung nodule"], "neg_labels": []},
        {"known_ontology": "ct_rate_18", "pos_labels": [], "neg_labels": []},
    ]
    l_abd, _ = loss_proto(
        vis,
        torch.nn.functional.normalize(torch.randn(12, 32), dim=-1),
        torch.nn.functional.normalize(torch.randn(12, 32), dim=-1),
        scale,
        metas_3d,
        ontology="abdomen_12",
    )
    l_mri, _ = loss_proto(
        vis,
        torch.nn.functional.normalize(torch.randn(8, 32), dim=-1),
        torch.nn.functional.normalize(torch.randn(8, 32), dim=-1),
        scale,
        metas_3d,
        ontology="mri_organ",
    )
    assert torch.isfinite(l_abd) and l_abd.item() > 0.0
    assert torch.isfinite(l_mri) and l_mri.item() > 0.0


def test_v6_domain_scoped_geom_koleo_txt_tuple_blend_and_base_anchor() -> None:
    torch.manual_seed(0)
    vis = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
    txt = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
    metas = [
        {
            "known_ontology": "cxr14_rex",
            "is_replay": False,
            "pos_labels": ["Effusion"],
            "finding_tuples": ["effusion|left|base|small"],
        },
        {
            "known_ontology": "cxr14_rex",
            "is_replay": False,
            "pos_labels": ["Effusion"],
            "finding_tuples": ["effusion|left|base|moderate"],
        },
        {
            "known_ontology": "cxr14_rex",
            "is_replay": False,
            "pos_labels": ["Cardiomegaly"],
            "finding_tuples": ["cardiomegaly|central|mediastinum|mild"],
        },
        {"known_ontology": "cxr14_rex", "is_replay": False, "pos_labels": [], "finding_tuples": []},
        {"known_ontology": "coco_replay", "is_replay": True, "pos_labels": [], "finding_tuples": []},
        {"known_ontology": "coco_replay", "is_replay": True, "pos_labels": [], "finding_tuples": []},
    ]
    geom = GeometricAlignmentLoss(
        rankclip_weight=0.35,
        rankclip_tuple_blend=0.25,
        diff_iso_weight=0.10,
        koleo_weight=0.04,
        koleo_txt_weight=0.02,
        modgap_weight=0.22,
        domain_scoped=True,
    )
    loss_g, metrics_g = geom(vis, txt, metas)
    assert torch.isfinite(loss_g) and loss_g.item() > 0.0
    assert "loss_koleo_txt" in metrics_g
    loss_g.backward()
    # Replay rows (indices 4, 5) must receive EXACTLY ZERO gradient from domain_scoped medical geometry!
    assert vis.grad is not None and txt.grad is not None
    assert float(vis.grad[4:].abs().max().item()) == 0.0
    assert float(txt.grad[4:].abs().max().item()) == 0.0
    assert float(vis.grad[:4].abs().max().item()) > 0.0

    # Base Anchor distillation acts ONLY on replay rows (mask=True)
    vis2 = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
    txt2 = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1).requires_grad_(True)
    base_v = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1)
    base_t = torch.nn.functional.normalize(torch.randn(6, 32), dim=-1)
    mask = torch.tensor([False, False, False, False, True, True])
    l_anc, m_anc = BaseAnchorDistillationLoss()(vis2, txt2, base_v, base_t, mask)
    assert torch.isfinite(l_anc) and l_anc.item() > 0.0
    l_anc.backward()
    assert float(vis2.grad[:4].abs().max().item()) == 0.0
    assert float(vis2.grad[4:].abs().max().item()) > 0.0
    assert "anchor_vis_cos" in m_anc


def test_v6_spatial_grounding_loss_and_anti_sink_and_dataset(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Create tiny 2-row SpatialMask2DDataset
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for name in ("a.png", "b.png"):
        Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img_dir / name)

    manifest = tmp_path / "seg.jsonl"
    rows = [
        {
            "id": "s1",
            "image": "images/a.png",
            "modality": "cxr",
            "source": "chestx_det",
            "pos_masks": {"consolidation": [[105, 255], [106, 255], [125, 255], [126, 255]]},
            "neg_concepts": ["pneumothorax", "effusion"],
        },
        {
            "id": "s2",
            "image": "images/b.png",
            "modality": "ct",
            "source": "amos22_ct",
            "pos_masks": {"liver": [[210, 255], [211, 255], [230, 255]]},
            "neg_concepts": ["spleen"],
        },
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds = SpatialMask2DDataset(manifest, image_size=56, grid_size=20, augment=True)
    assert len(ds) == 2
    batch = [ds[0], ds[1]]
    assert batch[0]["image"].size == (56, 56)
    w_seg = compute_seg_sample_weights(ds.rows, cxr_ratio=0.50)
    assert len(w_seg) == 2 and all(x > 0 for x in w_seg)

    # Anti-sink border loss detects a corner sink and produces gradients
    h_norm = torch.randn(2, 400, 16, requires_grad=True)
    with torch.no_grad():
        h_sink = h_norm.clone()
        h_sink[:, 19, :] += 10.0  # corner (0, 19) sink!
    h_sink.requires_grad_(True)
    l_sink, m_sink = compute_anti_sink_border_loss(h_sink, 20, 20)
    assert l_sink.item() > 0.0 and m_sink["border_amax_frac"] > 0.5

    # Full SpatialGroundingLoss forward + backward
    w_proj = torch.randn(32, 16, requires_grad=True)
    g_emb = torch.nn.functional.normalize(h_sink.amax(dim=1) @ w_proj.t(), dim=-1)
    p_emb = torch.nn.functional.normalize(h_sink @ w_proj.t(), dim=-1)
    concepts = ["consolidation", "effusion", "liver", "pneumothorax", "spleen"]
    prompts = sample_seg_concept_prompts(concepts, rng=random.Random(0), multilingual_prob=0.3)
    assert len(prompts) == 5
    c_emb = torch.nn.functional.normalize(torch.randn(5, 32), dim=-1)

    loss_seg = SpatialGroundingLoss(patch_weight=0.18, cf_amax_weight=0.12, global_weight=0.08, anti_sink_weight=0.05)
    l_tot, m_tot = loss_seg(g_emb, h_sink, p_emb, w_proj, c_emb, concepts, batch, 20, 20)
    assert torch.isfinite(l_tot) and l_tot.item() > 0.0
    assert "seg_patch_dice" in m_tot and "border_amax_frac" in m_tot
    l_tot.backward()
    assert h_sink.grad is not None and float(h_sink.grad.abs().max().item()) > 0.0


def test_v6_text_picker_3d_weights_and_config() -> None:
    row = {
        "text_long": "Full report.",
        "short_localized_en": "Left lower lobe consolidation.",
        "short_localized_pl": "Konsolidacja w dolnym płacie lewego płuca.",
        "hard_neg_spatial": "Right upper lobe consolidation.",
        "hard_neg_polarity": "No consolidation.",
    }
    random.seed(0)
    txt, hn = _pick_2d_or_3d_text(
        row,
        short_text_prob=0.0,
        multilingual_text_prob=0.0,
        paraphrase_text_prob=0.0,
        localized_short_prob=1.0,
        hard_neg_spatial_prob=1.0,
    )
    assert txt == "Left lower lobe consolidation."
    assert hn == "Right upper lobe consolidation."

    rows_3d = (
        [{"source": "ct_rate"} for _ in range(80)]
        + [{"source": "totalseg_mri"} for _ in range(10)]
        + [{"source": "abdomen_atlas"} for _ in range(10)]
    )
    w3 = compute_3d_sample_weights(rows_3d, mri_ratio=0.09, abdomen_ratio=0.09)
    tot = sum(w3)
    assert len(w3) == 100
    assert np.isclose(sum(w3[:80]) / tot, 0.82, atol=1e-4)
    assert np.isclose(sum(w3[80:90]) / tot, 0.09, atol=1e-4)
    assert np.isclose(sum(w3[90:]) / tot, 0.09, atol=1e-4)

    cfg = MultimodalEmbeddingConfig(
        output_dir="/tmp/radstral_v6_test",
        data_2d_dir="/tmp/d2",
        data_3d_dir="/tmp/d3",
        max_steps=10,
        cxr_prototype_ontology="cxr24",
        domain_scoped_geom=True,
        koleo_txt_weight=0.02,
        base_anchor_weight=0.15,
        batch_size_seg=16,
        seg_patch_weight=0.18,
        seg_cf_amax_weight=0.12,
        seg_global_weight=0.08,
        anti_sink_weight=0.05,
        max_logit_scale=75.0,
        siglip_bias_3d=-8.5,
        siglip_weight_3d=0.15,
        modgap_weight_3d=0.10,
        rankclip_weight_3d=0.25,
        use_weighted_sampling_3d=True,
        proto_3d_abdomen_weight=0.20,
    )
    assert cfg.cxr_prototype_ontology == "cxr24"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
