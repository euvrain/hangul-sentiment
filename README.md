# hangul-sentiment · 한국어 영화 리뷰 감성 분석

Fine-tuning Korean transformers (KLUE-RoBERTa, KLUE-BERT) to classify Naver movie reviews as positive or negative, compared against a TF-IDF baseline, with an error analysis of where the models still fail.

한국어 트랜스포머 모델(KLUE-RoBERTa, KLUE-BERT)을 파인튜닝해서 네이버 영화 리뷰를 긍정/부정으로 분류하고, TF-IDF 기준 모델과 비교하고, 모델이 아직 틀리는 부분을 오류 분석으로 정리한 프로젝트입니다.

## Results · 결과

Test set: 49,997 NSMC reviews. 테스트 세트: NSMC 리뷰 49,997개.

| Model | Accuracy | F1 | ms / review (batch 1) | Device |
| --- | --- | --- | --- | --- |
| TF-IDF (char 1-3) + logistic regression | 0.871 | 0.871 | 0.87 | CPU |
| klue/bert-base | 0.905 | 0.907 | 8.6 | T4 |
| **klue/roberta-base** | **0.909** | **0.911** | 8.6 | T4 |

KLUE-RoBERTa cuts the baseline's errors by about 30% (6,472 → 4,561 wrong out of 49,997). Both transformers trained for 3 epochs in about 25 minutes each on a Colab T4. RoBERTa has higher recall (0.930) than precision (0.893), so its most common mistake is calling a negative review positive.

KLUE-RoBERTa는 기준 모델의 오류를 약 30% 줄였어요(49,997개 중 6,472개 → 4,561개). 두 트랜스포머 모두 Colab T4에서 3에포크, 각각 약 25분 걸렸어요. RoBERTa는 재현율(0.930)이 정밀도(0.893)보다 높아서, 가장 흔한 실수는 부정 리뷰를 긍정으로 분류하는 거예요.

Full table with precision, recall, parameters and training time: [`results/comparison.md`](results/comparison.md).

## Data · 데이터

[NSMC](https://github.com/e9t/nsmc): 200,000 reviews from Naver Movies, 50/50 positive and negative (원래 150k 학습 / 50k 테스트).

Cleaning (`src/data.py`):
- Removed 5 empty train reviews and 3 empty test reviews
- Removed 3,813 exact duplicate reviews from train, so the same text can't land in both train and validation
- Held out 10% of train as a stratified validation set (seed 42): 131,563 train / 14,619 val / 49,997 test
- Median review length is 27 characters, so `max_length=128` truncates almost nothing

## Approach · 방법

**Baseline.** Character 1-3 gram TF-IDF with logistic regression. Korean is agglutinative: particles and endings attach to the stem (재밌다, 재밌네요, 재밌었음), so whitespace "words" rarely repeat. Character n-grams pick up the shared stem without a morphological analyzer.

**기준 모델.** 문자 1~3그램 TF-IDF와 로지스틱 회귀. 한국어는 교착어라서 조사와 어미가 어간에 붙기 때문에(재밌다, 재밌네요, 재밌었음) 띄어쓰기 단위 단어가 잘 반복되지 않아요. 문자 n그램은 형태소 분석기 없이도 공통 어간을 잡아내요.

**Fine-tuning.** Hugging Face `Trainer`, 3 epochs max with early stopping on validation F1, learning rate 2e-5, batch size 64, 10% warmup, fp16 on GPU, dynamic padding per batch. The checkpoint with the best validation F1 is scored once on the test set.

**Evaluation.** Accuracy, F1, precision, recall, confusion matrix, single-review latency (what a live API would see) and batched throughput. Every misclassified review is saved with the model's confidence.

## Error analysis · 오류 분석

_To fill in after training: read the 50 sampled errors in `results/roberta-base_error_sample.csv`, label each one, then summarize the categories here._

_학습 후 작성: `results/roberta-base_error_sample.csv`의 오류 50개를 읽고 하나씩 분류한 다음 여기에 정리하기._

| Category | Count / 50 | Example |
| --- | --- | --- |
| Sarcasm · 반어/비꼼 | | |
| Mixed sentiment (…지만) · 섞인 감정 | | |
| Slang / jamo only (ㅋㅋ, ㅠㅠ) · 신조어/자모 | | |
| Label noise · 라벨 오류 | | |
| Needs context · 맥락 필요 | | |

## Run it · 실행 방법

Baseline (any laptop, about 1 minute):

```bash
pip install -r requirements.txt
python -m src.data
python -m src.baseline
```

Fine-tuning needs a GPU. Open [`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb) in Google Colab, pick a T4 runtime, and Run all. Or on any GPU machine:

```bash
python -m src.train --model klue/roberta-base
python -m src.train --model klue/bert-base
python -m src.evaluate --compare
```

## Repo layout · 구조

```
src/data.py        download + clean NSMC, train/val/test split
src/baseline.py    TF-IDF + logistic regression
src/train.py       fine-tune any Hugging Face encoder
src/evaluate.py    test metrics, latency, error files, comparison table
src/metrics.py     shared scoring so every model is measured the same way
notebooks/         Colab notebook that runs everything end to end
results/           metrics JSON, comparison table, error samples
```
