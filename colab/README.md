# Colab steps (training + export; about 1 hour on a free T4)

Why Colab: on the development laptop Windows Smart App Control blocks PyTorch's DLLs, so nothing neural could be trained locally and the block was not bypassed.
The local app only needs `onnxruntime` + `tokenizers`; it loads the ONNX files these steps produce.

1. Upload `dist/vaidh_colab_bundle.zip` to Colab (Files pane) and open `colab/vaidh_colab.ipynb` (also inside the bundle). Runtime -> GPU.
2. Run cells in order: install, **build_dense** (embeds all 7,900 passages), **train_reranker** (ablation, epoch selection over 3 seeds, retrain + freeze both
   configurations), **train_meeting** (initial vs fine-tuned), **ocr_scans** (EasyOCR of the two scans and Hindi statute page 2).
   Run each script once with `--smoke` first (1 epoch, tiny) to catch errors cheaply.
3. The last cell zips everything to `artifacts_from_colab.zip`. Download it and unzip **into the `vaidh/` folder** so you get `vaidh/artifacts/dense`, `reranker/{with_hard_negatives,without_hard_negatives}`, `meeting/{initial,finetuned}`, `ocr/`.
4. Locally: `python scripts/eval_search.py`, `python scripts/eval_meeting.py`, `python scripts/eval_task1.py`, then `streamlit run app.py`.
