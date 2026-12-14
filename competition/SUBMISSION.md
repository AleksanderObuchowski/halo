# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Mistral-Multimodal-Embed-1B`
- Best-use tracks: `nebius`
- Team: thelion.ai
- Team lead: @AleksanderObuchowski
- Branch of the public fork that holds the final code: `submission`

## What changed and why

We added image–text and volume training in `halo/trainers/multimodal_embedding`. Distributed gradient caching exposes each image to negatives from four workers while replaying small chunks. Dense supervision teaches patch localization. Joint training from the dense moving average updates vision, text and temporal weights together.

## Result

[MedClipstral v14](https://huggingface.co/lion-ai/MedClipstral-1B) reached **0.791014** NIH14 zero-shot macro AUROC versus **0.579627** for Clipstral. Fixed weights per side, paired evaluation seeds 42, 43 and 44. Both encoders at 560 px, 64 images per batch, text batches of 128, up to 256 tokens. NIH14 has 2,000 images, RadDelta 600 pairs, ROCOv2 1,000 pairs and Flickr8k 500 pairs. One RTX 6000 PRO per evaluation, two in parallel. Training on 4 B300s used seed 2026, dense restart 2027 and joint seed 2026. Repeats evaluate fixed checkpoints. The separate nine-dataset ranking in the [technical writeup](https://huggingface.co/spaces/lion-ai/MedClipstral) uses a different protocol.

| Measurement | Clipstral | MedClipstral |
|---|---:|---:|
| NIH14 zero-shot macro AUROC | 0.579627 | 0.791014 |
| NIH14 sick vs sick AUROC | 0.538580 | 0.757148 |
| NIH14 linear probe AUROC | 0.675925 | 0.799455 |
| RadDelta 2D delta dir acc overall | 0.518333 | 0.830000 |
| RadDelta 2D delta dir acc sick vs sick | 0.516667 | 0.806667 |
| RadDelta 2D delta dir acc normal vs sick | 0.520000 | 0.853333 |
| RadDelta 2D delta txt antisym acc overall | 0.543333 | 0.826667 |
| RadDelta 2D delta txt antisym acc sick vs sick | 0.543333 | 0.810000 |
| RadDelta 2D cir clinical exact set hit5 | 0.090000 | 0.163333 |
| RadDelta 2D cir added finding prec5 | 0.090000 | 0.144667 |
| ROCOv2 mean R@1 | 0.212000 | 0.426000 |
| ROCOv2 mean R@5 | 0.416000 | 0.706000 |
| ROCOv2 mean R@10 | 0.531500 | 0.803000 |
| ROCOv2 i2t R@1 | 0.200000 | 0.429000 |
| ROCOv2 i2t R@5 | 0.408000 | 0.698000 |
| ROCOv2 i2t R@10 | 0.520000 | 0.801000 |
| ROCOv2 t2i R@1 | 0.224000 | 0.423000 |
| ROCOv2 t2i R@5 | 0.424000 | 0.714000 |
| ROCOv2 t2i R@10 | 0.543000 | 0.805000 |
| Flickr8k mean R@1 | 0.870000 | 0.863000 |
| Flickr8k mean R@5 | 0.983000 | 0.988000 |
| Flickr8k mean R@10 | 0.999000 | 0.997000 |
| Flickr8k i2t R@1 | 0.874000 | 0.856000 |
| Flickr8k i2t R@5 | 0.986000 | 0.990000 |
| Flickr8k i2t R@10 | 1.000000 | 0.998000 |
| Flickr8k t2i R@1 | 0.866000 | 0.870000 |
| Flickr8k t2i R@5 | 0.980000 | 0.986000 |
| Flickr8k t2i R@10 | 0.998000 | 0.996000 |

## How to reproduce

```bash
python -c 'from huggingface_hub import hf_hub_download; import hashlib,os,pathlib,subprocess,sys; p=pathlib.Path(hf_hub_download("lion-ai/Radstral-1B-Eval","eval_radstral.py",repo_type="dataset",revision="a9c2fc096a804d868542b19a76ef39d1baccc16c")); assert hashlib.sha256(p.read_bytes()).hexdigest()=="93d1450ae839aaff7fc78be4dea3ba9d717fe9c06389cdd93428d1c78ed83e85"; subprocess.run([sys.executable,str(p),"--model",os.getenv("MODEL","lion-ai/MedClipstral-1B" if pathlib.Path("scripts/benchmarks/eval_radstral.py").is_file() else "mistralai/Mistral-Multimodal-Embed-1B"),"--hf_eval_repo","lion-ai/Radstral-1B-Eval","--image_size","560","--seed",os.getenv("SEED","42"),"--output",os.getenv("OUTPUT","/tmp/medclipstral.json")],check=True)'
```

One RTX 6000 PRO, up to 1.7 minutes observed per run. Set `SEED` to 42, 43 or 44 and use distinct `OUTPUT` paths. The original checkout defaults to Clipstral and the submission defaults to MedClipstral. Set `MODEL` explicitly to select either. See [training, hashes and run records](../radstral/results/v14_halo/README.md) and the [project post](https://x.com/AlexObuchowski/status/2132205193521410113).

## What it builds on

[Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B), [v1](https://api.tokenfactory.nebius.com/v1/), [nih-chest-xray-14](https://huggingface.co/datasets/timm/nih-chest-xray-14), [ROCOv2-radiology](https://huggingface.co/datasets/eltorio/ROCOv2-radiology), [ReXGradient-160K](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K), [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE), [flickr8k](https://huggingface.co/datasets/jxie/flickr8k), [ChestX-Det-Dataset](https://github.com/Deepwise-AILab/ChestX-Det-Dataset), [22363012](https://figshare.com/articles/dataset/The_dataset_of_FracAtlas/22363012), [14825193](https://figshare.com/articles/dataset/GRAZPEDWRI-DX/14825193), [rad-dino](https://huggingface.co/microsoft/rad-dino), [2101.06983](https://arxiv.org/abs/2101.06983), [pmc_oa](https://huggingface.co/datasets/axiong/pmc_oa), [coco2017](https://huggingface.co/datasets/ariG23498/coco2017), [coco2017](https://huggingface.co/datasets/phiyodr/coco2017), [mscoco-1st-caption](https://huggingface.co/datasets/cat-state/mscoco-1st-caption), [ChestX-Det](https://huggingface.co/datasets/MedOtter/ChestX-Det), [amos22-ct-dataset](https://huggingface.co/datasets/MedOtter/amos22-ct-dataset), [amos22-mri-dataset](https://huggingface.co/datasets/MedOtter/amos22-mri-dataset), [AbdomenAtlas3.0Mini](https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini), [TotalSegmentator-MR-Lite](https://huggingface.co/datasets/YongchengYAO/TotalSegmentator-MR-Lite), [RadGenome-ChestCT](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT), [BHSD](https://huggingface.co/datasets/WuBiao/BHSD), [medpix-2.0-dataset](https://huggingface.co/datasets/architojha/medpix-2.0-dataset), [faq](https://openi.nlm.nih.gov/faq), [shcxr-lung-mask](https://www.kaggle.com/datasets/yoctoman/shcxr-lung-mask).

## Limits

Both data packages require access approval. The training inventory omits restricted files and some generated text. Full replay needs separate source agreements. The reported paired rerun used authorized access. Anonymous evaluation is currently blocked. Flickr8k R@1 and R@10 declined. Cross-patient change pairs do not establish longitudinal performance. Research only. See [training data](https://huggingface.co/datasets/lion-ai/Radstral-1B-Train) and [evaluation data](https://huggingface.co/datasets/lion-ai/Radstral-1B-Eval).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AleksanderObuchowski, 2026-12-13
