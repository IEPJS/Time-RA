# CLAUDE.md - Time-RA Codebase Guide

## Project Overview

**Time-RA** (Time Series Reasoning for Anomaly with LLM Feedback) is a novel multimodal reasoning framework for multi-task time series anomaly detection using Large Language Models (LLMs). The system identifies anomaly types in time series data and provides reasoning explanations.

**Paper**: [ArXiv](https://arxiv.org/abs/2507.15066)
**Dataset**: [RATs40K on HuggingFace](https://huggingface.co/datasets/Time-RA/RATs40K/tree/main)

## Repository Structure

```
Time-RA/
├── model/                    # Model implementations
│   ├── api_model.py          # Unified API for OpenAI/Azure/HuggingFace backends
│   └── hf_model.py           # HuggingFace model wrapper
├── prompts/                  # LLM prompt templates
│   ├── prompt_llama_anoclf_reason.py      # 15 univariate anomaly types
│   └── prompt_llama_multi_ano.py          # 8 multivariate anomaly types
├── metrics/                  # Evaluation metrics
│   └── similarity.py         # Cosine, TF-IDF, Levenshtein, token-based similarity
├── train/                    # Fine-tuning scripts (LoRA)
│   ├── train_sft_parser.py                # Univariate training
│   └── train_sft_parser_multivarious.py   # Multivariate training
├── labeling/                 # Data labeling/annotation utilities
│   ├── gen_reason_label_with_gpt.py       # Generate reasoning labels
│   ├── gen_reason_label_with_gpt_multi.py
│   └── rank_models.py
├── img/                      # Image assets
│   └── Time-RA.png
├── dataset/                  # Dataset directory (not in repo, user-provided)
├── result/                   # Output directory for evaluation results
│
# Main Evaluation Scripts
├── eval_anomaly_multiclf_reason.py              # Zero-shot evaluation
├── eval_anomaly_multiclf_reason_finetuning.py   # Fine-tuned model evaluation
├── eval_anomaly_multiclf_reason_vllm.py         # vLLM-optimized inference
├── eval_anomaly_multiclf_multivarious_reason.py # Multivariate evaluation
├── eval_anomaly_multiclf_multivarious_reason_finetuning.py
├── eval2file.py              # Parse results and compute metrics
│
# Shell Scripts (Batch Processing)
├── script-eval.sh                      # Evaluate 8 models (zero-shot)
├── script-finetune-eval.sh             # Fine-tune + evaluate
├── script-multivarious-eval.sh         # Multivariate zero-shot
└── script-finetune-multivarious-eval.sh # Multivariate fine-tune + eval
```

## Key Concepts

### Anomaly Types

**Univariate (15 types)** - defined in `prompts/prompt_llama_anoclf_reason.py`:
| ID | Type | Description |
|----|------|-------------|
| 0 | Normal Sequence | No abnormal situations |
| 1 | Point Anomaly | Single data point deviates from pattern |
| 2 | Periodic Change Anomaly | Periodic pattern disrupted |
| 3 | Trend Change Anomaly | Sudden change in long-term trend |
| 4 | Change Point Anomaly | Statistical properties change abruptly |
| 5 | Distributional Change Anomaly | Statistical distribution changes |
| 6 | Amplitude Anomaly | Amplitude exceeds normal bounds |
| 7 | Pattern Change Anomaly | Pattern suddenly changes form |
| 8 | Sparse Anomaly | Isolated anomalous patterns |
| 9 | Repeated Value Anomaly | Repeated values disrupt fluctuation |
| 10 | Sudden Flatline Anomaly | Series becomes flat |
| 11 | Drift Anomaly | Data drifts from normal level |
| 12 | Sudden Spike Anomaly | Data spikes and returns to normal |
| 13 | Continuous Segment Anomaly | Continuous segment deviates |
| 14 | Nonlinear Pattern Anomaly | Nonlinear changes break linear rule |

**Multivariate (8 types)** - defined in `prompts/prompt_llama_multi_ano.py`:
| ID | Type |
|----|------|
| 0 | Normal Sequence |
| 1 | Covariance Structure Anomaly |
| 2 | Temporal Dependency Anomaly |
| 3 | Trend Divergence Anomaly |
| 4 | Local Structural Jump Anomaly |
| 5 | Joint Space Anomaly |
| 6 | Principal Component Space Anomaly |
| 7 | Collinearity Shift Anomaly |

### Model Architecture

The framework uses a reasoning-based approach:
1. **Observation**: Input time series data
2. **Thought**: LLM generates reasoning explanation
3. **Action**: Anomaly type classification

Output format uses `\boxed1{}` for Thought and `\boxed2{}` for Action.

## Development Workflows

### Running Inference (Zero-Shot)

```bash
# Single model evaluation
python eval_anomaly_multiclf_reason.py \
    --openai_client_type hf_model \
    --model_name llama-3-8b \
    --model_path /path/to/llama-3-8b-instruct \
    --data_name RATs-Multi-TSImage_Reason \
    --saving_path result

# Batch evaluation (8 models)
bash script-eval.sh
```

### Fine-Tuning with LoRA

```bash
# Single model fine-tuning
accelerate launch --mixed_precision=bf16 --num_processes=4 --gradient_accumulation_steps=4 \
    train/train_sft_parser.py \
    --model_name /path/to/base/model \
    --save_path model_new/model-tsad-lora

# Batch fine-tune + evaluate
bash script-finetune-eval.sh
```

**LoRA Configuration** (in `train/train_sft_parser.py`):
- Rank (r): 8
- Alpha: 32
- Dropout: 0.05
- Target modules: `["qkv_proj", "o_proj"]`
- Learning rate: 5e-6
- Max sequence length: 512
- Mixed precision: BFloat16

### Evaluating Results

```bash
# Compare predictions vs ground truth
python eval2file.py
# Outputs: result/{model_name}_results.txt, .npy files
```

### API Client Types

Supported via `--openai_client_type`:
- `hf_model`: Local HuggingFace models (default)
- `openai`: OpenAI API
- `azure_openai`: Azure OpenAI with API key
- `azure_keyless`: Azure OpenAI with Azure AD auth

## Dependencies

**Core ML/DL**:
- `torch` - PyTorch for GPU computing
- `transformers` - HuggingFace model loading
- `peft` - Parameter-Efficient Fine-Tuning (LoRA)
- `accelerate` - Multi-GPU training
- `vllm` - Optimized inference (optional)
- `datasets` - HuggingFace datasets

**API Clients**:
- `openai` - OpenAI API
- `azure-identity` - Azure authentication

**Evaluation**:
- `scikit-learn` - Metrics (precision, recall, F1)
- `numpy` - Numerical operations
- `networkx` - AST similarity

**Python**: 3.8+ recommended

## Code Conventions

### Data Format

**Input Dataset** (`dataset/{data_name}.json`):
```json
{
  "TSAD_test": {
    "0": {
      "Observation": [1.0, 1.1, 1.2, ...],
      "Source": "domain_name"
    }
  },
  "TSAD_train": {
    "0": {
      "Observation": [...],
      "Thought": "reasoning text",
      "Action": "Point Anomaly",
      "Source": "domain_name"
    }
  }
}
```

**Output Format** (`result/{data_name}_Reason_by_{model_name}.json`):
```json
{
  "0": {
    "Thought": "reasoning text",
    "ActionID": 1,
    "Label": 0
  }
}
```

### Prompt Engineering

- Prompts are defined in `prompts/` directory
- Use `{our_observation}` and `{our_source}` placeholders
- Output extraction uses regex for `\boxed1{}` and `\boxed2{}`

### Response Parsing

Located in evaluation scripts:
```python
action_match = re.search(r"Action:\s*(.*)", res)
action = re.sub(r'(?:\\boxed\d+{)?\d*\.?\s*(.*?)}?$', r'\1', action).strip()
```

### Error Handling

- API calls use retry logic with exponential backoff
- Max retries: 10
- Retry sleep: 10 seconds
- Timeout: 20 seconds

## Common Commands

```bash
# Zero-shot univariate evaluation
python eval_anomaly_multiclf_reason.py --model_path /path/to/model --model_name model-name

# Zero-shot multivariate evaluation
python eval_anomaly_multiclf_multivarious_reason.py --model_path /path/to/model --model_name model-name

# Fine-tuned model evaluation
python eval_anomaly_multiclf_reason_finetuning.py --model_path /path/to/lora/model --model_name model-name

# vLLM-optimized inference
python eval_anomaly_multiclf_reason_vllm.py --model_path /path/to/model --model_name model-name

# Parse all results to LaTeX format
python eval2file.py
```

## GPU Requirements

- **Inference**: Single GPU (A100/V100/RTX4090 recommended)
- **Training**: 4 GPUs recommended (configurable)
- **Memory**: Dynamic batch sizing based on available VRAM (10GB-40GB+)
- **CUDA**: Set via `CUDA_VISIBLE_DEVICES=0,1,2,3`

## Supported Models

Pre-configured in shell scripts:
- DeepSeek-7b
- Gemma-2-2b, Gemma-7b
- LLaMA-3-8b, LLaMA-3.2-3B
- Phi-4-mini
- Qwen2.5-3b, Qwen2.5-7b

## Evaluation Metrics

**Classification Metrics**:
- Label Match (binary: Normal vs Anomaly)
- ActionID Match (multi-class: 15 or 8 types)
- Precision, Recall, F1-score

**Similarity Metrics** (for reasoning quality):
- Cosine Similarity (ELECTRA embeddings)
- TF-IDF Similarity
- Levenshtein Similarity
- Token Sequence Similarity

## Important Notes

1. **Dataset Path**: Update `path/RATs-Multi-TSImage_Reason.json` in training scripts
2. **Model Paths**: Update paths in shell scripts before running batch evaluations
3. **API Keys**: Set environment variables or use `--openai_key`, `--endpoint` arguments
4. **Results**: Output saved to `result/` directory by default
5. **Checkpointing**: Training saves LoRA adapters only, not full model weights
