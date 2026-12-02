# Hierarchical DPO with Diff-Mask for Cross-Lingual Code Translation

Code release for the paper's main method: supervised fine-tuning on
XLCoST-Instruct, CodeBLEU-based difficulty-aware sampling, online hierarchical
preference construction, and joint `L_DPO + L_H-DPO` optimization with a
line-diff token mask.

![Main framework of the proposed method](figures/main-3.png)

The PDF version of the framework figure is available at
[figures/main-3.pdf](figures/main-3.pdf).

## Repository Layout

```text
.
|-- README.md
|-- requirements.txt
|-- train.sh
|-- ours.sh
|-- inference.sh
|-- evaluation.sh
|-- figures/
|   |-- main-3.pdf
|   `-- main-3.png
|-- checkpoint/
|   `-- .gitkeep
|-- data/
|   `-- .gitkeep
|-- outputs/
|   `-- .gitkeep
|-- src/
|   |-- train.py
|   |-- prompt_utils.py
|   `-- ours/
|       |-- ours_common.py
|       |-- eval_codebleu_generation.py
|       |-- train_online_dpo_mask_v3.py
|       `-- train_masked_dpo_online_cg.sh
`-- evaluation/
    |-- vllm_inference.py
    `-- vllm_inference.sh
```

## Files

- `train.sh`: launches full-parameter supervised fine-tuning.
- `ours.sh`: end-to-end entry point for SFT preparation, CodeBLEU scoring,
  difficulty-aware sampling, and online H-DPO training.
- `inference.sh`: runs vLLM generation for the TransCoder-test-X directions.
- `evaluation.sh`: entry point for execution-based accuracy and CodeBLEU
  evaluation.
- `src/train.py`: supervised fine-tuning implementation.
- `src/prompt_utils.py`: shared chat-template and prompt-rendering helpers.
- `src/ours/train_online_dpo_mask_v3.py`: core online hierarchical DPO
  implementation, including preference construction, GT anchoring, diff-mask,
  and the joint `L_DPO + L_H-DPO` objective.
- `src/ours/ours_common.py`: shared parsing and prompt utilities for the main
  method.
- `src/ours/eval_codebleu_generation.py`: CodeBLEU scoring used for
  difficulty-aware sampling.
- `src/ours/train_masked_dpo_online_cg.sh`: launcher for the main H-DPO training
  stage.
- `evaluation/vllm_inference.py`: greedy vLLM inference.
- `evaluation/vllm_inference.sh`: shell wrapper for inference.
- `figures/main-3.png`: main framework figure displayed above.
- `figures/main-3.pdf`: PDF version of the framework figure.
- `requirements.txt`: Python dependencies for the released code.

The `checkpoint/`, `data/`, and `outputs/` directories are placeholders for
local model checkpoints, datasets, and run artifacts.

## Data and Reports

The XLCoST-Instruct training set, the TransCoder-test-X test sets, and the
evaluation reports for our method and the compared methods are available at:

<https://doi.org/10.5281/zenodo.24336577>

## Citation

Please cite the paper if you use this code.
