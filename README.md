# Derm OPD Triage Research Prototype

Research-only prototype for image-guided adaptive history taking in dermatology OPD triage.

Working title:

`Image-Guided Adaptive History Taking for Dermatology OPD Triage in Indian Skin Disorders`

The project combines lesion image classification, structured patient intake, adaptive follow-up questions, and a doctor-facing summary. It is designed for research workflow testing only.

This repository is not a clinical product. It must not be used for autonomous diagnosis, treatment decisions, or clinical deployment.

## Warnings

- Research use only
- Non-commercial use only
- Not for medical diagnosis
- Not for clinical deployment
- Doctor review required

## Three-Class Benchmark (v3)

[Open the v3 training notebook in Colab](https://colab.research.google.com/github/Abhigyan-Shekhar/skin-lesion-detect-model/blob/v3/notebooks/train_main_class_v3_colab.ipynb). It defaults to EfficientNet-B0 only. Follow the [Colab run instructions](docs/v3-colab-run.md) to check image availability before training and retrieve the held-out test result.

The three outputs are infectious, non-urgent dermatologic, and urgent referral. The benchmark ranks backbones on validation data using the average of macro recall and urgent-referral recall. `outputs_v3/benchmark_comparison.csv` is a validation leaderboard, not a test result. Read the selected model's held-out results in `outputs_v3/benchmark_summary.json`.

Compare thresholded accuracy with argmax accuracy and the majority-class baseline. Read urgent recall alongside urgent precision and the fraction of cases flagged: calling every case urgent gets perfect urgent recall. Top-3 and top-5 cannot distinguish models in a three-class task.

## Demo Screenshots

Research demo flow with bundled model selection, image upload, predictions, adaptive questions, and algorithm output.

| Model selection and upload | Prediction output |
| --- | --- |
| ![Model selection and lesion upload](docs/images/app-screenshots/disclaimer-gate.jpeg) | ![Prediction output and algorithm note](docs/images/app-screenshots/patient-intake.jpeg) |

| Algorithm output | Adaptive chat |
| --- | --- |
| ![Redacted algorithm output](docs/images/app-screenshots/model-output-redacted.jpeg) | ![Adaptive triage chat questions](docs/images/app-screenshots/adaptive-questions.jpeg) |

| Chat-informed reasoning | Structured question payload |
| --- | --- |
| ![Chat-informed algorithm result](docs/images/app-screenshots/doctor-summary.jpeg) | ![Algorithm output payload](docs/images/app-screenshots/export-workflow.jpeg) |

## What It Does

- Loads trained dermatology image classifiers from local checkpoints.
- Produces top-k broad-category predictions with confidence metadata.
- Collects patient basics, body-part details, lesion morphology, and symptoms.
- Runs the Abhigyan Algorithm to select adaptive history questions.
- Detects red flags and assigns doctor review priority.
- Generates a structured clinician-facing summary for review.

## Security and Privacy

- Do not commit API keys, credential files, patient identifiers, raw datasets, or trained checkpoints.
- Keep local secrets in environment variables, Colab runtime-only files, or platform secret managers.
- `.gitignore` excludes Python caches, raw data folders, output artifacts, checkpoints, metrics, and local credential files.
- Screenshots committed here are for demo documentation and should not include real patient identities or visible secrets.

## Milestone 1

Implemented in this scaffold:

- Metadata inspection with automatic column detection
- Split preparation with official-split priority and patient-level fallback
- EfficientNet-B0 fine-tuning for broad class prediction
- Evaluation with top-k metrics and confusion matrix
- Inference script for top-k predictions with disclaimer output

## Milestone 2

Implemented:

- Rule-based adaptive OPD-style question engine
- Category score adjustment from model top-k plus patient answers
- Red-flag detection and urgency level assignment
- Doctor-facing structured summary generator

The question engine does not produce a final diagnosis. It produces a provisional differential and review priority for clinician interpretation.

## Milestone 3

Current focus:

- Colab training workflow for EfficientNet-B0
- Drive-based DermaCon-IN dataset layout
- Training, evaluation, and artifact export

Notebook:

- `notebooks/train_effnet_b0_colab.ipynb`

Supporting guide:

- `docs/colab_training.md`

Later demo work:

- Streamlit research demo with disclaimer gate
- Patient intake form
- Image upload and preview
- Optional checkpoint inference
- Manual prediction fallback for workflow testing before training
- Adaptive question collection
- Doctor-facing summary view
- JSON and TXT export
- Hugging Face model card draft

Train the model first. The Streamlit demo should use `outputs/checkpoints/best.pt` after Colab training.

## Train On Colab

Use the notebook:

```text
notebooks/train_effnet_b0_colab.ipynb
```

Direct Colab link:

- [Train EfficientNet-B0 on Colab](https://colab.research.google.com/drive/1XJ1IGi2Gwntkn50t2eL8IyaUbGvrMf28#scrollTo=yixEUF6O8qPt)

Dataset source:

```text
https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/W7OUZM
```

The notebook uses DOI `10.7910/DVN/W7OUZM` and includes a Dataverse API download step:

```bash
python src/download_dataverse.py \
  --persistent_id doi:10.7910/DVN/W7OUZM \
  --output_dir data/raw
```

Recommended Drive layout:

```text
MyDrive/derm-opd-triage/
└── data/
    └── raw/
        ├── DATASET/
        │   └── *.jpg
        ├── METADATA/
        │   └── Skin_Metadata.csv
        ├── train_split.csv
        └── test_split.csv
```

In Colab:

1. Set runtime to GPU.
2. Mount Google Drive.
3. Clone this repo.
4. Install requirements.
5. Link Drive data into `data/raw`.
6. Run metadata inspection.
7. Prepare splits.
8. Train EfficientNet-B0.
9. Evaluate `outputs/checkpoints/best.pt`.
10. Copy outputs back to Drive.

## Example Colab inference result

The model trained in the Colab notebook above was tested on this uploaded example image:

![Example skin image](docs/images/vitiligo-example.jpg)

Colab upload and inference run:

![Colab inference output](docs/images/colab-inference-example.png)

Example command:

```bash
python src/inference.py \
  --checkpoint outputs/checkpoints/best.pt \
  --image melanoma.jpg \
  --top_k 5
```

Example output:

```json
{
  "top_predictions": [
    {
      "label": "Pigmentary Disorders",
      "probability": 0.638876
    },
    {
      "label": "Inflammatory Disorders",
      "probability": 0.175527
    },
    {
      "label": "Infectious Disorders",
      "probability": 0.125669
    },
    {
      "label": "Other skin disorders",
      "probability": 0.036746
    },
    {
      "label": "No Definite Diagnosis",
      "probability": 0.012299
    }
  ],
  "confidence_level": "moderate",
  "disclaimer": "Research-only. Not a diagnosis. Doctor review required. Non-commercial use only. Not for clinical deployment."
}
```

This example shows the model assigning the highest probability to `Pigmentary Disorders` for the uploaded test image. This remains a research-only output and requires doctor review.

## Optional HAM10000 / ISIC-Style Dermoscopy Model

This is a separate workflow for dermoscopy-style lesion labels such as `mel`, `nv`, `bcc`, `bkl`, `akiec`, `df`, and `vasc`. It does not replace the DermaCon-IN OPD triage model.

Use:

- `notebooks/train_ham10000_colab.ipynb`
- `configs/efficientnet_b0_ham10000.yaml`
- `src/prepare_ham10000.py`
- `docs/ham10000_training.md`

Expected Drive layout for Colab:

```text
MyDrive/derm-opd-triage-ham10000/
└── data/
    └── raw/
        ├── HAM10000_metadata.csv
        ├── HAM10000_images_part_1/
        │   └── ISIC_*.jpg
        └── HAM10000_images_part_2/
            └── ISIC_*.jpg
```

Prepare splits:

```bash
python src/prepare_ham10000.py \
  --metadata data/ham10000/raw/HAM10000_metadata.csv \
  --image_dirs data/ham10000/raw/HAM10000_images_part_1 data/ham10000/raw/HAM10000_images_part_2 \
  --output_dir data/ham10000/splits
```

Train:

```bash
python src/train.py \
  --config configs/efficientnet_b0_ham10000.yaml
```

Evaluate:

```bash
python src/evaluate.py \
  --checkpoint outputs_ham10000/checkpoints/best.pt \
  --split data/ham10000/splits/test.csv \
  --output_dir outputs_ham10000
```

## Modality-Gated Model Reasoning

Do not run both models on the same ordinary uploaded image. Select the branch from the image modality:

- Clinical photograph: DermaCon-IN OPD branch
- Dermoscopic image: HAM10000 lesion branch
- Both images: run both branches only when both valid image types are supplied
- Unknown modality: abstain and request the correct image type

The Streamlit app follows this gate and also performs basic image-quality checks for blur, lighting, framing, and low color information before inference.

The older dual-model helper is kept for compatibility, but new triage flows should use modality-gated inference:

```bash
streamlit run app/streamlit_app.py
```

The resulting payload keeps probability spaces separate:

- DermaCon-IN: broad OPD / clinical context
- HAM10000: lesion-specific differential

Use the adaptive question tab to ask one question at a time. After each answer, the app updates a belief state containing image predictions, patient context, previous answers, positive/negative findings, red flags, current differential, uncertainty, and questions already asked. Questioning stops on urgent red flags, stable differential, low uncertainty, low expected utility, maximum question budget, no remaining questions, or abstention.

## Expected data layout

Place the dataset like this:

```text
data/raw/
├── DATASET/
│   └── *.jpg
└── METADATA/
    └── Skin_Metadata.csv
```

Optional official split files may also be present:

- `data/raw/train_split.csv`
- `data/raw/test_split.csv`

## Setup

```bash
pip install -r requirements.txt
```

## Inspect metadata

```bash
python src/inspect_metadata.py \
  --metadata data/raw/METADATA/Skin_Metadata.csv \
  --image_dir data/raw/DATASET
```

If automatic column detection is ambiguous, the script prints all available columns and candidate mappings so you can pass explicit overrides in later steps.

## Prepare splits

```bash
python src/prepare_splits.py \
  --metadata data/raw/METADATA/Skin_Metadata.csv \
  --output_dir data/splits
```

Optional explicit split files:

```bash
python src/prepare_splits.py \
  --metadata data/raw/METADATA/Skin_Metadata.csv \
  --train_split data/raw/train_split.csv \
  --test_split data/raw/test_split.csv \
  --output_dir data/splits
```

## Train EfficientNet-B0

```bash
python src/train.py \
  --config configs/efficientnet_b0.yaml
```

Optional label override if auto-detection is wrong:

```bash
python src/train.py \
  --config configs/efficientnet_b0.yaml \
  --label_column main_class
```

## Evaluate

```bash
python src/evaluate.py \
  --checkpoint outputs/checkpoints/best.pt \
  --split data/splits/test.csv
```

## Run inference

```bash
python src/inference.py \
  --checkpoint outputs/checkpoints/best.pt \
  --image path/to/image.jpg
```

## Run adaptive question engine

The primary adaptive workflow is the `Abhigyan Algorithm`. On v3 it preserves the three model categories: an urgent-referral score is not a diagnosis of an infection or a tumor. The history rules update those scores only for explicit answers to recognized questions. Scores are research heuristics, not calibrated probabilities after history is added.

Clinical and dermoscopic predictions are scored within their own label spaces. In the diagnosis-guided pathway, follow-up questions are ranked from the updated differential, not just the original image ranking. See the [fusion evaluation protocol](change_logs/v3-recall-3class.md#fusion-experiments-a--b--c) for the distinction between simulated and observed history.

It uses:

- lesion-image top-k predictions
- patient basics
- body-part affected
- lesion metadata such as color, shape, border, size, pattern, pigmentation, and scaling or ulceration
- red-flag answers collected during questioning

The algorithm does not make an autonomous diagnosis. It ranks likely disease groups, asks common lesion-history questions first, then adds disease-specific questions for patterns such as tinea, furuncle or carbuncle, suspicious pigmented lesions, and depigmented lesions.

Use model predictions from `src/inference.py` or provide equivalent JSON:

```bash
python src/question_engine.py \
  --predictions '{"top_predictions":[{"label":"tinea corporis","probability":0.42},{"label":"eczema","probability":0.21}]}' \
  --patient_context '{"age":34,"sex":"female","occupation":"teacher","body_part_affected":"forearm","chief_complaint":"itchy circular rash for three weeks","lesion_color":"red","lesion_shape":"annular","lesion_border":"raised","lesion_size":"2 cm","lesion_pattern":"ring with central clearing","lesion_pigmentation":"erythematous","lesion_surface_change":"mild scaling","lesion_count":"Single"}' \
  --answers '{"lesion_duration":"3 weeks","lesion_progression":"gradually increasing","itching":true,"ring_shaped":true,"central_clearing":true,"scaling_at_border":true,"pain":false,"fever":false}' \
  --output outputs/predictions/question_engine_output.json
```

The output includes:

- adaptive questions selected by the Abhigyan Algorithm
- updated diagnosis-guided differential
- red flags
- urgency level
- doctor review priority
- research-only disclaimer

## Generate doctor-facing summary

```bash
python src/summary_generator.py \
  --patient '{"patient_id":"P001","age":34,"sex":"female","region":"Karnataka","occupation":"teacher","education":"graduate","body_part_affected":"forearm","chief_complaint":"itchy circular rash for three weeks","lesion_color":"red","lesion_shape":"annular","lesion_border":"raised","lesion_size":"2 cm","lesion_pattern":"ring with central clearing","lesion_pigmentation":"erythematous","lesion_surface_change":"mild scaling","lesion_count":"Single"}' \
  --predictions '{"top_predictions":[{"label":"tinea corporis","probability":0.42},{"label":"furuncle","probability":0.22},{"label":"melanoma","probability":0.18},{"label":"vitiligo","probability":0.10}],"confidence_level":"low"}' \
  --engine_output outputs/predictions/question_engine_output.json \
  --answers '{"lesion_duration":"3 weeks","lesion_progression":"gradually increasing","itching":true,"ring_shaped":true,"central_clearing":true,"scaling_at_border":true,"pain":false,"fever":false}' \
  --output_json outputs/predictions/opd_summary.json \
  --output_txt outputs/predictions/opd_summary.txt
```

The summary now includes:

- doctor-style chief complaint and HPI
- patient-entered body-part and lesion metadata
- model differential
- relevant positives and negatives
- red flags
- suggested triage for doctor review

## Launch Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

The app shows a required research-only disclaimer before the workflow. It now collects patient basics, body-part affected, lesion metadata, adaptive questions from the Abhigyan Algorithm, and a doctor-style summary. For a trained model, use the default checkpoint path `outputs/checkpoints/best.pt` or enter another checkpoint path in the app.

## Publish to Hugging Face

Review and complete before publishing:

- `model_card/README.md`
- dataset license obligations in `LICENSE_NOTICE.md`
- trained checkpoint and evaluation metrics under `outputs/`
- any redistribution constraints from DermaCon-IN / Harvard Dataverse

## Notes on leakage prevention

If a patient identifier exists, splitting is done at patient level so a patient does not appear in more than one split. If no patient identifier is available, the split script falls back to stratified image-level splitting and prints a warning.
