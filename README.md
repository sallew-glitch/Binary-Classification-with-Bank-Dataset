# Binary Classification with a Bank Dataset

A post-competition study of Kaggle's [Playground Series S5E8](https://www.kaggle.com/competitions/playground-series-s5e8/): predict whether a bank customer subscribes to a term deposit. Submissions are scored on ROC AUC.

The [2nd-place solution](https://www.kaggle.com/competitions/playground-series-s5e8/writeups/2nd-place-yet-another-ensemble) was a stack of 59 models, and its author noted that many of them weren't fully tuned or run with the best feature set. This project asks a narrower question: **how close can 4–8 well-built models get to that ensemble?**

## Results

Private leaderboard scores come from late submissions, so they don't appear on the official leaderboard. The rank is where the score would have placed among the 3,367 teams.

| Run | Model | Features | CV AUC | Private LB | Rank |
|---|---|---|---|---|---|
| `lgb_baseline` | LightGBM | 16 raw columns | 0.96923 | 0.97007 | 883 |
| `lgb_orig` | LightGBM | raw + original data appended as rows | 0.96920 | – | – |
| `lgb_fe_orig` | LightGBM | + original-data target rates and counts | 0.97400 | – | – |
| `lgb_fe_orig_freq` | LightGBM | + value frequencies | 0.97424 | – | – |
| `lgb_fe_orig_freq_te` | LightGBM | + per-fold target encoding (71 features) | 0.97496 | 0.97582 | 429 |
| `lgb_fe_lr02` | LightGBM | same, learning rate 0.05 → 0.02 | 0.97524 | – | – |
| `lgb_tuned` | LightGBM | same, Optuna-tuned | 0.97538 | 0.97603 | 421 |
| `xgb_fe` | XGBoost | same 71 features, untuned | 0.97496 | – | – |
| `cat_fe` | CatBoost | same 71 features, untuned, learning rate 0.1 | 0.97435 | – | – |
| `stack_lr_3` | Logistic regression stack | logits of `lgb_tuned`, `xgb_fe`, `cat_fe` | 0.97543 | – | – |
| `stack_lgb_raw_3` | LightGBM stack | same logits + 16 raw columns | 0.97540 | – | – |
| `lgb_pairs` | LightGBM | + target encoding of all 120 column pairs (191 features), tuned | 0.97575 | 0.97645 | 377 |
| `xgb_pairs` | XGBoost | same 191 features, untuned | 0.97539 | – | – |
| `stack_lr_pairs_3` | Logistic regression stack | logits of `lgb_pairs`, `xgb_pairs`, `cat_fe` | 0.97585 | – | – |
| `stack_lr_5` | Logistic regression stack | logits of all five tree models above | **0.97601** | **0.97656** | **369** |
| `logreg_pairs` | Logistic regression | same 191 features, scaled, one-hot categories | 0.96905 | – | – |
| `stack_lr_6` | Logistic regression stack | `stack_lr_5` models + `logreg_pairs` | 0.97602 | – | – |
| `nn_pairs` | Neural network (MLP) | same 191 features + learned embedding per raw column value | 0.97291 | – | – |
| `stack_lr_6nn` | Logistic regression stack | `stack_lr_5` models + `nn_pairs` | 0.97602 | – | – |
| `stack_lr_7` | Logistic regression stack | all seven models | 0.97604 | – | – |
| — | 2nd place (59-model ensemble) | | | 0.97794 | 2 |

Every run is logged in [results.csv](results.csv).

## What has worked so far

- **The original dataset helps as features, not as rows.** The competition data was generated from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing). Appending its 45k rows to training did nothing (−0.00003). Using it to compute the target rate and count for each value of each column gave the largest single gain (+0.0048).
- **Per-fold target encoding** on the competition data added +0.0007. It uses an inner cross-fit, so no row sees its own label.
- **Target encoding of column pairs** (e.g. `month × day`) added about +0.0004 to both LightGBM and XGBoost. Trees can find interactions on their own, but an encoded pair hands them the joint target rate directly.
- **Tuning** added +0.0004 in total, mostly from the lower learning rate. The Optuna search ran on fold 0 only, and its gain held on the four folds it never saw.
- **XGBoost and CatBoost score below LightGBM on their own** and add little in a simple blend so far (best: 80% LightGBM + 20% CatBoost, CV 0.97542, +0.00004). CatBoost's predictions differ more from LightGBM's than XGBoost's do, which makes it the more useful one for stacking.
- **Stacking the three models adds +0.00005.** A logistic regression on their logits gives stable weights across folds (about 0.75 LightGBM, 0.12 each for XGBoost and CatBoost). A LightGBM meta-model that also sees the raw columns does no better. The three tree models are too similar for stacking to help much on their own; stacking the original and pair-encoded versions together (5 models) gains more (+0.00026 over the best single model), because the two feature sets make the models differ.
- **Logistic regression is too weak to help** (0.96905). Its predictions differ a lot from the trees' (rank correlation 0.90 with `lgb_pairs`, against 0.98–0.99 among the trees), but adding it to the stack gains only +0.00001 and it gets a slightly negative weight.
- **The neural network is stronger than logistic regression but still behind the trees** (0.97291). It peaks after 4–7 passes over the data and then overfits. Adding it to the stack gains +0.00001; all seven models together reach 0.97604, +0.00003 over the five trees, which is within noise. Non-tree models would need to get much closer to the trees' score to be useful here.
- **CV picks the right winners, but overstates the size of recent gains.** Every submission has ranked in the same order on CV and on the leaderboard, so experiments are judged on CV and submitted rarely. The private score used to come out 0.0008–0.0009 above CV; for `lgb_pairs` it was 0.0007 above and for `stack_lr_5` 0.00055 above, so the stack's CV gain of +0.00026 over `lgb_pairs` became +0.00011 on private.

## Project structure

```
src/
  config.py      paths, seed, column lists
  data.py        loads competition + original data; fixed 5-fold split
  features.py    original-data stats, frequencies, per-fold target encoding
  cv.py          run_cv(): trains a model on every fold and saves OOF/test predictions
  preprocess.py  scaling / one-hot / value vocabularies for logistic regression and the NN
models/
  lgb_baseline.py, lgb_orig.py, lgb_fe.py   LightGBM experiments
  lgb_tune.py                               learning-rate run, Optuna search, final run
  xgb_fe.py, cat_fe.py                      XGBoost and CatBoost
  pairs_fe.py                               LightGBM / XGBoost with column-pair target encoding
  logreg.py, nn.py                          logistic regression and neural network (PyTorch)
  stack.py                                  level-2 stacking on saved OOF predictions
  params/lgb_tuned.json                     best LightGBM parameters
results.csv      one row per run
```

Every model uses the same fold assignment and saves its out-of-fold and test predictions to `artifacts/`, ready for stacking. A new model only needs a `fit_predict(X_tr, y_tr, X_va, y_va, X_te)` function passed to `run_cv`.

## Reproducing

Requires Python 3.11 with `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `optuna`, `torch` and the `kaggle` CLI (with an API token, and the competition rules accepted on Kaggle).

```bash
# competition data
kaggle competitions download -c playground-series-s5e8 -p data/competition
unzip data/competition/playground-series-s5e8.zip -d data/competition

# original UCI dataset (bank-full.csv)
curl -L -o data/original/bank_marketing.zip https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
unzip data/original/bank_marketing.zip -d data/original
unzip data/original/bank.zip -d data/original

# run any experiment from the project root
python -m models.lgb_baseline
python -m models.lgb_fe
python -m models.lgb_tune        # stages: lr, search, final
python -m models.xgb_fe
python -m models.cat_fe 0.1      # optional learning rate
python -m models.pairs_fe        # LightGBM + XGBoost with pair encoding
python -m models.logreg
python -m models.nn
python -m models.stack lgb_tuned xgb_fe cat_fe lgb_pairs xgb_pairs --name stack_lr_5
```

The data isn't included in this repository: Kaggle's competition rules don't allow redistributing it. Results were produced on CPU (14 cores); a full 5-fold LightGBM run takes 4–20 minutes, XGBoost about 30, CatBoost about 100.

## Next steps

- Regularise the neural network (more dropout, smaller embeddings, several seeds averaged) so it gets close enough to the trees to add to the stack

## License

[MIT](LICENSE)
