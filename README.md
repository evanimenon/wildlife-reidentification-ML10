# Wildlife re-identification (ML Monsoon 2026, Group 29 / Kaggle team "ML 10")

Our code for ML Project 3, a Kaggle competition on telling individual hyenas and
leopards apart from camera-trap photos.

Final submission: **v20, public score 0.86466**. The first baseline scored 0.73843.

The full write-up is in [`final_report.ipynb`](final_report.ipynb). It rebuilds the CSVs of our
three chosen models (v1, v9, v20) and has the data and error analysis.

## The task

Every test photo shows a hyena or a leopard. For each one we give up to 5 guesses
of which known animal it is. If we think it is an animal that never appears in the
training set, we guess `new_individual`.

The score is MAP@5. A correct answer in first place gets 1 point, second place 1/2,
third 1/3, and so on. Nothing is scored if the right answer is not in the 5 guesses.
The score is the average over all test photos.

| | Train photos | Train animals | Test photos |
|---|---|---|---|
| Hyena | 1,912 | 205 | 1,217 |
| Leopard | 5,251 | 345 | 1,574 |

The rules only allow the features that come with the data:

- **MiewID features**: one vector of 2,152 numbers per photo, made by a
  pretrained network. Photos of the same animal tend to have similar vectors.
- **SIFT keypoints**: up to 500 points per photo, each with a position and a
  128-number description of the texture around it (a spot, a rosette, a scar).

No deep learning, no other pretrained models, and nothing computed from the
images themselves. PCA, LDA, linear models, nearest neighbours and classical SIFT
matching are all allowed.

## How it works

The final model (v20) goes through these steps for each species.

1. **Better features.** We apply PCA whitening to the MiewID vectors, so a few
   strong directions (pose, lighting) don't dominate the similarity, and LDA,
   which uses the training labels to pull photos of the same animal together.
   Similarity is a mix of the two.
2. **Graph re-ranking.** Test and train photos are put in one similarity graph.
   k-reciprocal re-ranking keeps only neighbours that are close in both
   directions, and label propagation lets animal names spread through the
   graph. This also links test photos to each other, which helps spot new animals.
3. **LNBNN keypoint evidence.** Every SIFT keypoint of a species goes into one
   nearest-neighbour index. Each keypoint of a test photo votes for the training
   photos whose keypoints are nearest to it. Keypoints that match many animals
   equally well give small votes. This searches the whole training set, not just
   the top candidates, and was our biggest single gain (0.846 to 0.862). Method
   from HotSpotter (Crall et al., 2013).
4. **SIFT matching.** For the 20 most likely animals, we match the test photo's
   keypoints against that animal's most similar photos and its photos from the
   same side. RANSAC keeps only matches that agree on one geometric
   transformation, and we count them. The top 5 candidates are checked against
   25 photos each.
5. **Ranking and new animals.** Two small models give the probability that the
   photo is a new animal and the probability that each candidate is correct. We
   rescale the new-animal probability so that 31% of test photos are expected to
   be new; we measured this share with a probe submission. All labels, including
   `new_individual`, are then sorted by probability. Sorting by probability is
   the best order for MAP@5.
6. **Ensemble.** Steps 1 to 5 run with three slightly different settings, and the
   three sets of probabilities are averaged.

### How we checked each change

Animals are photographed in bursts, so a random hold-out puts near-copies of a
test photo in the training set and makes every method look too good. The real
test comes from other encounters. Our validation (`src/reid_eval.py` with
`REID_SPLIT=encounter`) groups each animal's photos into encounters and holds
out whole encounters.

We chose settings on seeds 5 and 6, then checked them on seeds 0 to 4 and 10 to 14,
which were not used for tuning. Each change is compared with a bootstrap over
animals, which gives a 95% confidence interval. Only changes that held up on the
other seeds went to Kaggle.

## Results

| Version | Change | Kaggle public |
|---|---|---|
| v1 | cosine similarity, fixed threshold for new animals | 0.73843 |
| v2 | probability ranking for `new_individual` | 0.77951 |
| v3 | PCA whitening + LDA | 0.79661 |
| v4 | SIFT matching, links between test photos | 0.81158 |
| v5 | encounter validation, k-reciprocal re-ranking, label propagation | 0.82019 |
| v6 | PCA/LDA retuned (overfit, no gain) | 0.81632 |
| v7 | share of new animals set to 31% | 0.82756 |
| v8 | cleaner SIFT (RootSIFT, mutual nearest neighbours) | 0.83642 |
| v9 | SIFT on the top 20 candidates and same-side photos | 0.84223 |
| v10 | same-side average photo as a feature | 0.84192 |
| v12 | SIFT on 25 photos for the top 5 candidates | 0.84202 |
| v13 | ensemble of three models | 0.84426 |
| v16 | v13, near-duplicate animal pairs placed at rank 2 | 0.84352 |
| v19 | v13 ensemble with denser SIFT, plus LNBNN on leopards | 0.86212 |
| **v20** | **v19 plus LNBNN on hyenas** | **0.86466** |

Every version has a git tag, and its commit message has the validation numbers
and the ideas we tried and dropped.

## Folders

```
src/            the pipeline used for the submissions
  reid_eval.py           loads the data, encounter splits, MAP@5, bootstrap comparisons
  representations.py     PCA whitening and LDA
  graph_rerank.py        k-reciprocal re-ranking and label propagation
  transductive.py        links between test photos (v4)
  sift_match.py          SIFT + RANSAC matching, cached on disk
  lnbnn.py               LNBNN keypoint evidence
  novelty_policy.py      probabilities for new animals and candidates
  metric_learning.py     encounter LDA (not used in the final model) and flank sides
  make_submission.py     every submitted version; writes its CSV to submissions/
  postprocess_v16_v17.py v16 and v17, made by editing finished CSVs
final_report.ipynb  final report: three models, analysis, results
analysis/       one-off studies: label-noise audit, validation vs Kaggle gap, SIFT tests
  results/      saved per-photo validation scores used in the report
baselines/      first-week baseline and PCA experiments
submissions/    every CSV we uploaded to Kaggle
```

## Running it

We used Python 3.12.

```bash
pip install -r requirements.txt
```

Put the competition data in `projectwild3/` (it is not in the repo):

```
projectwild3/
  reid_student_data_main/   train.csv, test.csv, miewid_features.npy, miewid_ids.csv, sample_submission.csv
  sift_features_train.npz
  sift_features_test.npz
```

To use another location, set `WILDLIFE_DATA_DIR` to the `reid_student_data_main` folder.

Build a submission:

```bash
python3 src/make_submission.py v20
```

This writes `submissions/submission_v20.csv`. The first run builds the SIFT and
LNBNN caches in `projectwild3/cache/` and takes a long time (the LNBNN index alone
takes about 17 minutes). After that, a run takes about 10 minutes. Any older
version can be rebuilt the same way and gives the same file.

Score the baseline on the validation splits:

```bash
REID_SPLIT=encounter python3 src/reid_eval.py
```

## References

- J. Crall, C. Stewart, T. Berger-Wolf, D. Rubenstein, S. Sundaresan. HotSpotter:
  patterned species instance recognition. WACV 2013. (LNBNN)
- Z. Zhong, L. Zheng, D. Cao, S. Li. Re-ranking person re-identification with
  k-reciprocal encoding. CVPR 2017.
- R. Arandjelović, A. Zisserman. Three things everyone should know to improve
  object retrieval. CVPR 2012. (RootSIFT)
- D. Lowe. Distinctive image features from scale-invariant keypoints. IJCV 2004. (SIFT)
