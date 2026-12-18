# hangul-sentiment · 한국어 영화 리뷰 감성 분석

**Fine-tuned KLUE-RoBERTa reaches 0.909 accuracy and 0.911 F1 on 49,997 Korean movie reviews, up from 0.871 for a TF-IDF baseline, with a hand-labeled analysis of the errors that remain.**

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

Full table with precision, recall, parameters and training time: [`results/comparison.md`](results/comparison.md). Model details and limitations: [`MODEL_CARD.md`](MODEL_CARD.md).

**How these were validated.** Each transformer was scored once on the official NSMC test set, using the checkpoint with the best validation F1 (validation F1: RoBERTa 0.912, BERT 0.907). The numbers come from `results/*.json`, written by `src/evaluate.py` in the Colab run. I reran the baseline in December 2026 with scikit-learn 1.9.1 and got the same accuracy and F1 (0.871), with 6,452 errors instead of 6,472. The committed `results/baseline.json` is the original run. The fine-tuning was not rerun because it needs a GPU.

**Hugging Face model:** TODO: not uploaded yet. The last cell of `notebooks/colab_finetune.ipynb` pushes the model to `euvrain/klue-roberta-nsmc`. Add the link here after running it.

![Baseline vs fine-tuned models](images/model_comparison.png)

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

50 randomly sampled KLUE-RoBERTa test errors (seed 42), each read and categorized by hand. Full list with English notes: [`results/roberta-base_error_sample.csv`](results/roberta-base_error_sample.csv).

KLUE-RoBERTa 테스트 오류 50개를 무작위로 뽑아(시드 42) 하나씩 읽고 직접 분류했어요.

| Category | Count / 50 | Example |
| --- | --- | --- |
| No sentiment · 감정 없음 | 10 | `.............`, `병건아` (just a name) |
| Needs context · 맥락 필요 | 10 | `안구에 쓰나미가 몰아친다.` ("a tsunami in my eyes" = cried a lot) |
| Mixed sentiment · 섞인 감정 | 8 | `다좋은데 내용이 평이함` ("all good, but the plot is plain") |
| Label noise · 라벨 오류 | 7 | `배우 활용이 아깝네요 ㅠ` ("what a waste of the actors"), labeled positive |
| Off topic · 주제 이탈 | 7 | `아싸 1등이다 ㅋㅋㅋ` ("yay, first comment") |
| Slang · 신조어/구어체 | 5 | `진짜 연기 대~~~~박`, `왕식상` |
| Sarcasm · 반어 | 2 | `다세포소녀가 이렇게 재밌을줄이야` ("who knew it would be THIS fun") |
| Negation · 부정 표현 | 1 | `보고 또 봐도 안지겨운` ("never gets boring") |

![Error categories](images/error_categories.png)

**What this shows.** About half of the remaining errors (24 of 50) are not really model mistakes: the review has no opinion, is about something other than the movie, or carries the wrong label. NSMC labels come from star ratings, and Naver required at least 10 characters, so some reviews are filler (`짱10자이다디디ㅏㅇㅇ`). The real failures (16 of 50) are mixed reviews, informal slang, and sarcasm, plus 10 that need outside context. These are the hard parts of Korean review text, and the reason a model pretrained on informal comments (KcELECTRA) is the natural next experiment.

**정리.** 남은 오류의 약 절반(50개 중 24개)은 사실 모델의 실수가 아니에요. 의견이 없거나, 영화와 상관없거나, 라벨이 틀렸어요. NSMC 라벨은 별점에서 왔고 네이버는 최소 10자를 요구해서, 글자 수를 채우려는 리뷰도 있어요. 진짜 실패(50개 중 16개)는 섞인 감정, 신조어, 반어이고, 10개는 외부 맥락이 필요해요. 한국어 리뷰에서 가장 어려운 부분이라서, 구어체 댓글로 사전 학습한 KcELECTRA가 자연스러운 다음 실험이에요.

## How to run · 실행 방법

Baseline and figures (any laptop, a few minutes, no GPU):

```bash
git clone https://github.com/euvrain/hangul-sentiment.git
cd hangul-sentiment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data       # downloads NSMC into data/
python -m src.baseline   # TF-IDF + logistic regression, writes results/baseline.json
python -m src.figures    # redraws images/ from results/
```

Fine-tuning needs a GPU. Open [`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb) in Google Colab, pick a T4 runtime, and Run all. Or on any GPU machine:

```bash
python -m src.train --model klue/roberta-base
python -m src.train --model klue/bert-base
python -m src.evaluate --compare
```

## Requirements · 요구 사항

Python 3.10+. `requirements.txt` pins the versions I verified for the data pipeline, baseline and figures. `torch`, `transformers` and `accelerate` are listed with minimum versions only, because the Colab run didn't record exact versions (TODO: pin them from the next Colab run with `pip freeze`).

## What I would do next · 다음 단계

- Publish the model to Hugging Face and add the link above.
- Fine-tune KcELECTRA, which was pretrained on informal Korean comments, to target the slang and mixed-sentiment errors.
- Relabel the 7 label-noise reviews to estimate how much of the remaining error is in the labels rather than the model.

## Repo layout · 구조

```
src/data.py        download + clean NSMC, train/val/test split
src/baseline.py    TF-IDF + logistic regression
src/train.py       fine-tune any Hugging Face encoder
src/evaluate.py    test metrics, latency, error files, comparison table
src/metrics.py     shared scoring so every model is measured the same way
notebooks/         Colab notebook that runs everything end to end
src/figures.py     README figures from results/
results/           metrics JSON, comparison table, error samples
images/            figures used in this README
MODEL_CARD.md      model card for the fine-tuned KLUE-RoBERTa
```
