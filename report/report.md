<div class="title-page" markdown="1">

# Music Analysis with Supervised and Unsupervised Learning

<div class="sub">Genre classification and clustering of Spotify tracks from their acoustic features</div>

**Author:** Sejida Ben Abdellatif

**Institution:** IADE – Universidade Europeia

**Course:** Aprendizagem Automática Aplicada (Applied Machine Learning), Master's in Creative Computing and AI

**Date:** December 2026

</div>

# 1. Introduction and objectives

Streaming services describe every track with a small set of acoustic descriptors such as energy, danceability or acousticness. Genre labels, on the other hand, are assigned by people and reflect culture, region and marketing as much as sound. This project asks one central question: **can acoustic features clearly separate music genres, or do different genres overlap substantially in the feature space?**

The question is approached from two complementary directions:

1. **Supervised learning.** Train classifiers (Logistic Regression, Decision Tree, Linear SVC) to predict 15 broad genres from 14 track features, and evaluate them with accuracy, macro-F1 and confusion matrices.
2. **Unsupervised learning.** Cluster all tracks with K-Means *without* using genre labels, visualise the result with PCA, and compare the clusters with the genres only afterwards (crosstab, Adjusted Rand Index, Normalised Mutual Information).

If genres were acoustically distinct, both approaches would recover them: classifiers would be accurate and clusters would align with genres. The results below show that this is only partly true.

All numbers in this report come from the notebook `notebooks/music_analysis.ipynb` (identical code in `src/music_analysis.py`), run with a fixed seed (`random_state = 42`). The result tables are stored in `results/` and the figures in `figures/`.

# 2. Dataset

**Source.** The data is a modified version of the *Spotify Tracks Dataset* published on Kaggle [1], provided by the course as `data/spotify.csv` (semicolon-separated). Track identifiers, names and artists are not part of this version.

**Size.** The raw file has **114,000 rows and 15 columns**: 14 features and the target `track_genre`, with **114 genres** of roughly 1,000 tracks each.

**Features.** `duration_ms`, `explicit` (binary), `danceability`, `energy`, `key` (0–11), `loudness` (dB), `mode` (major = 1 / minor = 0), `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` (BPM) and `time_signature`. Most are Spotify audio descriptors scaled to [0, 1] [2].

**Target and genre selection.** Classifying all 114 genres, many of them near-synonyms (e.g. *rock*, *alt-rock*, *hard-rock*), would mostly measure label noise. A fixed group of **15 broad, well-known genres** with different musical profiles was therefore chosen from musical knowledge *before* any model was trained: ambient, blues, classical, country, disco, edm, folk, hip-hop, jazz, latin, metal, pop, punk, reggae and rock. Clustering (Section 6) uses all 114 genres.

**Class distribution.** After cleaning (Sections 3 and 4), the modelling set contains **9,354 tracks**. The classes are moderately imbalanced (Figure 1): *latin* is the smallest class with **262 tracks (2.8 %)** and *ambient* the largest with **900 tracks (9.6 %)**, a largest/smallest ratio of **3.44**.

<figure markdown="1">
![Genre distribution](../figures/02_genre_distribution.png){style="width:68%"}
<figcaption>Figure 1. Number of tracks per selected genre after cleaning (n = 9,354).</figcaption>
</figure>

# 3. Preprocessing

**Type conversion.** Four columns (`energy`, `acousticness`, `instrumentalness`, `valence`) were read as text because some values use a decimal comma in scientific notation (e.g. `8,00E-05`; 1, 45, 263 and 129 values respectively). They were converted to numbers. `explicit` was stored as Portuguese booleans (`VERDADEIRO` / `FALSO`) and mapped to 1 / 0.

**Missing values.** After conversion the dataset contains **0 missing values** in every column. An explicit `dropna` on the 14 features and the target is also applied to the modelling dataframe just before the train/test split, so that no incomplete row can reach a model. It removed **0 rows** (9,354 before, 9,354 after). The same safeguard exists for the clustering data.

**Duplicates.** **10,997 rows** are exact duplicates (identical in all 15 columns, genre included) and were removed (114,000 → 103,003 rows). Duplicates that share all features but carry *different* genres are a separate problem and are discussed in Section 4.

**Impossible values.** Boxplots (`figures/01_boxplots_outliers.png`) and summary statistics revealed values that are musically impossible: 124 tracks with `tempo = 0` and 130 with `time_signature = 0`. These **131 rows** (the sets overlap) were treated as measurement errors and removed (103,003 → 102,872). Extreme but valid values (e.g. 594 tracks longer than ten minutes, 17 shorter than 30 s) were kept, because they are real tracks.

**Scaling.** Features have very different ranges (duration in milliseconds, loudness in negative dB, most descriptors in [0, 1]). Logistic Regression, Linear SVC, PCA and K-Means are distance- or gradient-based and therefore sensitive to scale, so `StandardScaler` is applied. In the supervised part it sits inside a scikit-learn `Pipeline` and is fitted on the training set only, which avoids test-set leakage. The Decision Tree is scale-invariant and uses raw features.

**Encoding.** `key` and `time_signature` are categorical in nature but were kept as integers. An extension experiment one-hot encoded them (14 → 28 features) on exactly the same split. The difference is negligible (Table 1), so the simpler numeric encoding was retained.

<div class="tcap">Table 1. Numeric vs one-hot encoding of key and time_signature (test set).</div>

| Model | Macro-F1 numeric | Macro-F1 one-hot | Accuracy numeric | Accuracy one-hot |
|---|---|---|---|---|
| Logistic Regression | 0.331 | 0.333 | 0.374 | 0.371 |
| Linear SVC | 0.304 | 0.301 | 0.376 | 0.369 |
| Decision Tree | 0.239 | 0.239 | 0.297 | 0.297 |

# 4. Ambiguous duplicate tracks

**How the problem arises.** In the Spotify dataset a track was collected once per genre playlist in which it appeared. The same recording can therefore occur several times with *identical* audio features but *different* genre labels: a song may be listed under both *rock* and *punk*, or *latin* and *reggae*. Because identifiers are absent, "same track" is defined operationally as **identical values in all 14 features**. For these rows the features cannot tell the labels apart, and neither can any classifier.

**How many cases.** In the raw data, **13,891 distinct feature vectors** occur under more than one genre (30,505 rows share their feature vector with another row). Table 2 quantifies the problem after exact-duplicate and invalid-value removal, together with the **accuracy ceiling**: the best accuracy any feature-only classifier could reach, obtained by predicting the most frequent label inside every group of identical feature vectors.

<div class="tcap">Table 2. Ambiguous duplicates (identical features, different genres).</div>

| Data | Rows | Feature vectors with 2+ genres | Rows involved | Accuracy ceiling |
|---|---|---|---|---|
| All 114 genres (clustering data) | 102,872 | 13,890 | 33,397 | 0.810 |
| 15 selected genres, before removal | 11,299 | 910 | 1,945 | 0.908 |
| 15 selected genres, after removal | 9,354 | 0 | 0 | 1.000 |

**How the code handles them.** Inside the 15-genre modelling set, **1,945 rows** belong to songs labelled with two or more of the selected genres. The labels most affected are latin (330 rows), reggae (266) and rock (200), followed by blues (165), hip-hop (161) and pop (156). Since there is no way to know which label is "correct", the code removes **all copies** of these songs (step 13), reducing the set from 11,299 to 9,354 tracks. Keeping one copy at random would have introduced arbitrary labels, and keeping all copies would have created contradictory training examples.

**Effect on classification and evaluation.** This decision matters for three reasons.

- *Leakage between train and test.* If the copies had been kept, a random split would place one copy in the training set and the other in the test set. The model would then be evaluated on feature vectors it had already seen, but with a different label. After cleaning, the modelling set contains **0 duplicated feature vectors**, and **0 test rows** have an exact copy in the training set, so the test score is not inflated by memorised duplicates.
- *A ceiling on accuracy.* With the ambiguous rows kept, no model could exceed **0.908** accuracy on the 15 genres. After removal the ceiling is 1.000, so the remaining errors reflect real acoustic overlap rather than contradictory labels.
- *Shift in class balance and difficulty.* Removal is not uniform: latin loses more than half of its tracks (592 → 262) and reggae 42 % (638 → 372). These genres share many songs with others, which suggests that they are inherently the least separable. Removing the ambiguous songs makes the evaluation cleaner, but it also slightly *favours* the model, because the hardest cases are excluded. Reported scores therefore describe performance on tracks with a single unambiguous label.

For clustering (Section 6) the ambiguous rows across all 114 genres are **kept**: 33,397 rows (32.5 %) share their feature vector with a differently labelled row. K-Means never sees the labels, so they cannot leak, but they set an upper bound on how well any partition of the features can agree with the genre labels (ARI/NMI).

# 5. Supervised learning

**Models and hyperparameters.** Three classifiers of increasing flexibility were compared, all with `random_state = 42` and the default scikit-learn settings unless stated:

- **Logistic Regression** (multinomial, `max_iter = 1000`), after standardisation. A linear and interpretable baseline.
- **Linear SVC** (`C = 1`), after standardisation. A linear max-margin alternative.
- **Decision Tree** (`max_depth = 5`). A non-linear model whose depth is restricted to limit overfitting and keep it readable.

The data was split 80/20 with **stratification** on genre (7,483 training and 1,871 test tracks). The per-genre proportions agree to within 0.001 between the two sets.

**Why `class_weight = "balanced"`.** The classes range from 262 to 900 tracks (ratio 3.44, Section 2). An unweighted model minimises the average loss per *track*, so it gains accuracy by favouring large genres and rarely predicting small ones. The primary metric is **macro-F1**, which weighs every genre equally. Balanced weights (`n_samples / (n_classes · n_class)`) make the training objective match this metric. Table 3 tests the choice on the same split.

<div class="tcap">Table 3. Effect of class weighting (test set, same split and hyperparameters).</div>

| Model | Macro-F1 none | Macro-F1 balanced | Accuracy none | Accuracy balanced | Min. class recall none | Min. class recall balanced |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.326 | **0.331** | 0.392 | 0.374 | 0.012 | 0.037 |
| Linear SVC | 0.278 | **0.304** | 0.379 | 0.376 | 0.000 | 0.000 |
| Decision Tree | 0.208 | **0.239** | 0.297 | 0.297 | 0.000 | 0.000 |

Balanced weighting increases macro-F1 for all three models: +0.005 for Logistic Regression, +0.026 for Linear SVC and +0.031 for the Decision Tree. It costs some accuracy for the linear models (Logistic Regression 0.392 → 0.374), the expected trade-off when predictions are no longer pulled towards the large classes. For Logistic Regression the recall of the worst-recognised genre triples (0.012 → 0.037). The gain is modest for the best model, but it is consistent in direction, and it is aligned with the metric used to compare models. `class_weight = "balanced"` was therefore kept for all models.

**Results.** Table 4 summarises the test-set metrics. **Logistic Regression is the best model** on macro-F1 (0.331) and balanced accuracy (0.341). Linear SVC has a marginally higher accuracy (0.376 vs 0.374) but a lower macro-F1 (0.304), because it neglects small classes (rock recall 0.00, latin 0.04). The Decision Tree is clearly weakest (macro-F1 0.239), and it does not correctly recognise a single track of five genres (recall 0.00 for blues, country, pop, reggae and rock). All three models score well above the 1/15 ≈ 0.067 chance level, but far below a usable genre classifier. Training and test macro-F1 are close (Logistic Regression 0.350 vs 0.331), so the models **underfit rather than overfit**: the limitation lies in the features, not in model variance.

<div class="tcap">Table 4. Test-set performance (n = 1,871).</div>

| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro-F1 | Weighted F1 | Train macro-F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.374 | 0.341 | 0.333 | 0.341 | **0.331** | 0.369 | 0.350 |
| Linear SVC | 0.376 | 0.331 | 0.303 | 0.331 | 0.304 | 0.343 | 0.313 |
| Decision Tree | 0.297 | 0.267 | 0.245 | 0.267 | 0.239 | 0.277 | 0.258 |

**Per-class results and confusion matrix.** For Logistic Regression (Figure 2) the F1 score varies strongly between genres. **Ambient (0.64), classical (0.62) and metal (0.55)** are recognised best. They sit at the extremes of the acoustic space: very acoustic, quiet and instrumental, or very loud and energetic. **Rock (0.05), blues (0.12), latin (0.16), pop (0.19) and reggae (0.20)** are hardly recognised. The confusion matrix shows *why*: errors follow musical similarity. Classical is confused with ambient (24 % of classical tracks), punk with metal (25 %), rock is spread over punk (22 %), country (20 %) and metal (16 %), and latin over reggae (19 %), edm (15 %) and disco (13 %). Genres defined by culture, language or instrumentation rather than by loudness, energy or acousticness overlap heavily in this feature space.

<figure markdown="1">
![Confusion matrix LR](../figures/03_confusion_matrix_logistic_regression.png){style="width:76%"}
<figcaption>Figure 2. Confusion matrix of Logistic Regression, normalised by true genre (diagonal = recall).</figcaption>
</figure>

# 6. Unsupervised learning

**Data and features.** Clustering uses **all 102,872 cleaned tracks** of the 114 genres and the same **14 features**, standardised with `StandardScaler`. The genre label is *not* used as input. It is used only afterwards to interpret the clusters.

**Algorithms.** *PCA* (2 components) is used for visualisation. The first two components explain only **32.2 %** of the variance (21.0 % + 11.1 %). PC1 is driven by loudness (0.504), energy (0.499) and, negatively, acousticness (−0.433), so it is an "acoustic/calm ↔ energetic/loud" axis. PC2 is driven by danceability (0.448) and valence (0.432) against duration (−0.397) and instrumentalness (−0.318). *K-Means* (`n_init = 10`) is the clustering algorithm. It is simple and scales to 100,000 tracks, and its centroids can be read directly as cluster profiles.

**Extension.** Because K-Means treats the binary and integer columns (`explicit`, `mode`, `key`, `time_signature`) as continuous distances, a second model was fitted on the **10 continuous acoustic features only**.

# 7. Cluster selection

**Procedure.** K-Means was fitted for every k from 2 to 15. Three criteria were recorded (Figure 3): the **inertia** (elbow method), the **silhouette score** (on a random sample of 10,000 tracks, seed 42, for speed) and the **size of the smallest cluster**. Genre labels were deliberately *not* used to choose k.

<figure markdown="1">
![Elbow and silhouette](../figures/05_elbow_silhouette.png){style="width:92%"}
<figcaption>Figure 3. Elbow curve (left) and silhouette score (right) for k = 2…15, all 14 features.</figcaption>
</figure>

<div class="tcap">Table 5. K-selection values (all 14 features; selected excerpt of results/kmeans_k_selection.csv).</div>

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | **9** | 10 | 11 | 12 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0.187 | 0.205 | 0.113 | 0.121 | 0.114 | 0.125 | 0.136 | **0.139** | 0.128 | 0.123 | 0.119 | 0.116 |
| Smallest cluster % | 25.2 | 8.7 | 8.7 | 8.7 | 6.8 | 6.6 | 1.0 | **1.0** | 1.0 | 1.0 | 0.1 | 0.0 |

**Why k = 9.** The elbow curve decreases smoothly without a clear bend, so it does not identify a single k. The silhouette is highest at k = 3 (0.205) and k = 2 (0.187). Such partitions are too coarse to describe 114 genres, however: they mainly separate acoustic/quiet music from loud/energetic music, the same split that PC1 already shows. Among the more detailed solutions (k ≥ 4), the silhouette has a **local maximum at k = 9 (0.139)**. From k = 12 onwards, clusters containing only 0.1 % of the tracks appear, a sign of over-splitting. The code therefore selects **k = 9**, a compromise between separation and level of detail. All silhouette values are low (< 0.21), however, which already shows that the tracks do not form well-separated natural groups. For the acoustic-only extension the same procedure gives a silhouette maximum among k ≥ 3 at **k = 7 (0.175)** (k = 2: 0.240), which was used there.

**Cluster profiles.** The standardised centroids (Figure 4) give the clusters clear acoustic identities. Cluster 8 (991 tracks, 1.0 %) is **spoken word** (mean speechiness 0.862) and is 80.8 % *comedy*. Cluster 6 (6,267) is **quiet, acoustic and instrumental** (acousticness 0.874, instrumentalness 0.808, loudness −21.3 dB), led by new-age, ambient, sleep, classical and piano. Cluster 0 (10,689) is **long instrumental electronic** music (mean duration 313 s, instrumentalness 0.775): minimal-techno, detroit-techno, techno. Cluster 2 is defined by high **liveness** (0.757, live recordings: pagode, sertanejo, samba), and cluster 1 by **explicit = 1** (emo, sad, j-dance). Clusters 3 (28,156) and 4 (19,778), the two largest, differ mainly in **mode** (major = 1.00 vs minor = 0.00), and cluster 7 by a low time signature. These three clusters are artefacts of the discrete columns rather than musical groups, which motivated the acoustic-only extension.

<figure markdown="1">
![Cluster profile heatmap](../figures/07_cluster_profiles_heatmap.png){style="width:86%"}
<figcaption>Figure 4. Standardised mean feature values per cluster (K-Means, k = 9).</figcaption>
</figure>

**Clusters vs genres.** The crosstab of cluster and genre (`results/genre_by_cluster_k9.csv`) shows that only cluster 8 is dominated by one genre (comedy, 80.8 %). In every other cluster the most frequent genre accounts for at most 11.8 % (new-age in cluster 6), and in the two largest clusters for only 2.3 % (j-idol, cluster 3) and 1.8 % (turkish, cluster 4). Only three genres (detroit-techno, new-age, minimal-techno) are concentrated in one cluster, meaning no second cluster holds more than 10 % of their tracks, while genres such as soul, french, happy and british are spread over five clusters. The external agreement is correspondingly low (Table 6). The ARI is close to 0, meaning the partition agrees with genres little more than a random one would. The NMI of 0.15–0.17 shows that the clusters carry some genre information. Removing the discrete columns improves NMI slightly (0.151 → 0.168) without changing ARI materially.

<div class="tcap">Table 6. Agreement between clusters and genre labels (computed after clustering).</div>

| Features | k | ARI | NMI |
|---|---|---|---|
| All 14 features | 9 | 0.015 | 0.151 |
| Acoustic only (10 features) | 7 | 0.016 | 0.168 |

The clusters thus describe **sound types** (spoken word, quiet-instrumental, electronic, live, loud-energetic) that cut *across* genre labels, not the genres themselves.

# 8. Discussion

**Answer to the research question.** Both approaches give the same answer. Acoustic features separate genres only at the extremes of the feature space (ambient, classical, metal, comedy, techno). Most genres overlap substantially. The best classifier reaches a macro-F1 of 0.331 on 15 genres, and unsupervised clusters agree with genres at ARI ≈ 0.02. The supervised errors (punk ↔ metal, classical ↔ ambient, rock spread everywhere) and the clusters (sound types mixing many genres) point to the same conclusion: genre is only partly an acoustic property.

**Limitations.**

- *Label quality.* Genre labels come from playlists and are not exclusive. Ambiguous songs had to be removed, which excludes the hardest cases and may make the scores optimistic. Duplicates were detected only by exact feature identity. Near-duplicates (remasters, live or radio edits of the same song) cannot be identified without track IDs and may remain.
- *Features.* The 14 high-level descriptors summarise a whole track in a few numbers and miss timbre, instrumentation, rhythm patterns, lyrics and language, which define genres such as latin, reggae or blues.
- *Models and tuning.* Hyperparameters were fixed (e.g. `max_depth = 5`, `C = 1`) and not tuned with cross-validation. Results come from a single 80/20 split, without confidence intervals.
- *Clustering.* K-Means assumes spherical clusters of similar size and is driven by binary columns such as `mode`. The silhouette was computed on a 10,000-track sample, and the low silhouette values indicate no strong cluster structure.

**Next steps.** (1) Tune hyperparameters with stratified cross-validation and report mean ± standard deviation. (2) Try non-linear ensembles (Random Forest, gradient boosting), which may exploit feature interactions. (3) Use richer audio representations (MFCCs, spectrogram embeddings) or lyrics. (4) Treat genre as multi-label instead of discarding ambiguous songs. (5) Explore density-based or mixture-model clustering (DBSCAN/HDBSCAN, Gaussian mixtures) and Gower-type distances for mixed feature types.

# 9. Conclusion

This project cleaned a 114,000-track Spotify dataset (type fixes, 10,997 exact duplicates, 131 impossible values, 1,945 ambiguous multi-genre rows) and analysed it with supervised and unsupervised methods. With balanced class weights, Logistic Regression was the best classifier for 15 genres (accuracy 0.374, macro-F1 0.331). It recognised acoustically extreme genres well (ambient, classical, metal) and failed on culturally defined ones (rock, blues, latin, pop). K-Means with k = 9, chosen with elbow, silhouette and cluster-size criteria, produced interpretable sound-type clusters that align poorly with genres (ARI 0.015, NMI 0.151). Acoustic features capture *how* music sounds, but genre labels encode more than sound. Reliable genre recognition therefore needs richer features or labels that allow overlap.

# References

<div class="refs" markdown="1">

[1] M. Pandya, "Spotify Tracks Dataset," Kaggle, 2022. https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

[2] Spotify for Developers, "Web API Reference – Get Track's Audio Features." https://developer.spotify.com/documentation/web-api/reference/get-audio-features

[3] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[4] P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.

[5] L. Hubert and P. Arabie, "Comparing partitions," *Journal of Classification*, vol. 2, pp. 193–218, 1985.

[6] G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," *IEEE Transactions on Speech and Audio Processing*, vol. 10, no. 5, pp. 293–302, 2002.

[7] G. James, D. Witten, T. Hastie and R. Tibshirani, *An Introduction to Statistical Learning*, 2nd ed. Springer, 2021.

</div>
