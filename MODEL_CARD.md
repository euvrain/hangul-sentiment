# Model card: KLUE-RoBERTa fine-tuned on NSMC

**Model:** `klue/roberta-base` fine-tuned for binary sentiment (negative / positive) on Korean movie reviews.

**Hugging Face:** TODO: not uploaded yet. Run the "publish to Hugging Face Hub" cell in `notebooks/colab_finetune.ipynb` (it pushes to `euvrain/klue-roberta-nsmc`), then replace this line with the link.

## Intended use

- Classifying short, informal Korean movie or product reviews as positive or negative.
- A portfolio and research example of Korean NLP fine-tuning, with a TF-IDF baseline and an error analysis.

**Not intended for:** decisions about individual people, text that is not review-like (news, legal, medical), or languages other than Korean. Reviews with no opinion still get a positive or negative label, because the model has no neutral class.

## Training data

[NSMC](https://github.com/e9t/nsmc) (Naver Sentiment Movie Corpus): 200,000 Naver Movies reviews, labeled positive or negative from their star rating, about 50/50.

- Cleaning (`src/data.py`): removed 5 empty train reviews, 3 empty test reviews and 3,813 exact duplicates in train.
- Split: 131,563 train / 14,619 validation (10% of train, stratified, seed 42) / 49,997 test (the official NSMC test file).

## Training

| Setting | Value |
|---|---|
| Base model | `klue/roberta-base` (110.6M parameters) |
| Epochs | 3 (early stopping on validation F1) |
| Learning rate | 2e-5, 10% warmup |
| Batch size | 64 |
| Max length | 128 tokens (median review is 27 characters) |
| Precision | fp16 |
| Seed | 42 |
| Hardware | Colab Tesla T4, 25.4 minutes |

Code: `src/train.py`. Exact settings are saved in `results/roberta-base.json`.

## Evaluation

Scored once on the 49,997-review test set with the checkpoint that had the best validation F1.

| Model | Accuracy | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| TF-IDF (char 1-3) + logistic regression | 0.8706 | 0.8706 | 0.8765 | 0.8647 |
| klue/bert-base | 0.9051 | 0.9067 | 0.8980 | 0.9156 |
| **klue/roberta-base (this model)** | **0.9088** | **0.9113** | 0.8929 | 0.9304 |

- Validation: accuracy 0.9106, F1 0.9123.
- Errors: 4,561 of 49,997 test reviews, vs 6,472 for the baseline (about 30% fewer).
- Speed: 8.55 ms per review at batch size 1 and 874 reviews per second batched, on a T4.

## Limitations

From 50 randomly sampled test errors, read and labeled by hand (`results/roberta-base_error_sample.csv`):

- **Not real model mistakes (24 of 50):** reviews with no opinion (10), reviews about something other than the movie (7), and wrong labels (7). NSMC labels come from star ratings, so some are noisy.
- **Needs outside context (10 of 50):** idioms and references, such as "a tsunami in my eyes" meaning the viewer cried a lot.
- **Real failures (16 of 50):** mixed sentiment (8), slang (5), sarcasm (2), negation (1).
- Recall (0.930) is higher than precision (0.893), so the most common mistake is calling a negative review positive.
- Trained only on Naver Movies reviews. Performance on other domains or newer slang has not been measured.

## Citation

NSMC: Lucy Park, https://github.com/e9t/nsmc
KLUE: Park et al., 2021, "KLUE: Korean Language Understanding Evaluation"
