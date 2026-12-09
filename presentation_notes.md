# Speaker notes: Music Analysis with Supervised and Unsupervised Learning

Slides: [presentation.pdf](presentation.pdf) (source: `presentation/slides.html`).
Planned total: **13 min 15 s** for 15 slides. All numbers are taken from the notebook outputs.

| # | Slide | Time | Cumulative |
|---|---|---|---|
| 1 | Title | 0:30 | 0:30 |
| 2 | Problem & objectives | 0:45 | 1:15 |
| 3 | Dataset | 1:00 | 2:15 |
| 4 | Preprocessing | 0:45 | 3:00 |
| 5 | Ambiguous duplicates | 1:15 | 4:15 |
| 6 | Supervised approach & class weighting | 1:00 | 5:15 |
| 7 | Classification results | 1:00 | 6:15 |
| 8 | Where the model fails | 1:00 | 7:15 |
| 9 | Clustering approach | 0:45 | 8:00 |
| 10 | Choosing k | 1:00 | 9:00 |
| 11 | What the clusters are | 1:00 | 10:00 |
| 12 | Clusters vs genres | 0:45 | 10:45 |
| 13 | Limitations & next steps | 0:45 | 11:30 |
| 14 | Conclusion | 0:45 | 12:15 |
| 15 | Questions | 1:00 | 13:15 |

---

### 1. Title (0:30)
Hello, I'm Sejida Ben Abdellatif. My project asks whether a computer can recognise the genre of a song from its acoustic features alone, and whether songs group into genres naturally when no labels are given.

### 2. Problem & objectives (0:45)
The central question is on the slide: do acoustic features separate genres, or do genres overlap? I attack it from two sides. First, supervised: three classifiers predict 15 genres. Second, unsupervised: K-Means clusters the tracks without labels, and I check afterwards whether the clusters match genres. If genres were acoustically distinct, both should work.

### 3. Dataset (1:00)
The data is the Spotify Tracks dataset from Kaggle, in a course version: 114,000 tracks, 114 genres, and 14 features such as energy, danceability, acousticness, loudness and tempo. Many of the 114 genres are near-synonyms, so for classification I fixed 15 broad genres *before* training anything. After cleaning, 9,354 tracks remain. The classes are not balanced: latin has 262 tracks and ambient 900, a ratio of 3.44. That will matter for class weighting.

### 4. Preprocessing (0:45)
Some numbers used a decimal comma, which I fixed, and the explicit flag was converted to 0/1. There were no missing values, and an explicit dropna before the split confirms it: 0 rows dropped. I removed 10,997 exact duplicates and 131 tracks with impossible values such as tempo zero. Scaling happens inside a pipeline fitted on the training data only. One-hot encoding of key and time signature gave no gain, so I kept them numeric.

### 5. Ambiguous duplicates (1:15)
This is the most important data issue. The same song appears once per genre playlist, with identical features but a different label. Across the whole dataset, 13,890 feature vectors carry two or more genres, covering 33,397 rows, about a third of all tracks. Within my 15 genres it affects 1,945 rows. We can't know which label is right, so I removed all copies. Keeping them would cause two problems. First, leakage: one copy lands in training and the other in test. After cleaning, no test row has a copy in training. Second, an accuracy ceiling: with them kept, even a perfect model could not exceed 0.908. The removal hits latin and reggae hardest, which tells us these genres overlap most with others.

### 6. Supervised approach & class weighting (1:00)
I used a stratified 80/20 split and three models: Logistic Regression, Linear SVC, and a Decision Tree of depth 5. My main metric is macro-F1, which treats every genre equally. Because the classes are imbalanced, I set class_weight to balanced, so the training loss also treats every genre equally. The table shows the check on the same split: balanced weighting raises macro-F1 for all three models, at the cost of a little accuracy for Logistic Regression.

### 7. Classification results (1:00)
Logistic Regression is the best model with a macro-F1 of 0.331 and an accuracy of 0.374. Linear SVC has almost the same accuracy but a lower macro-F1, because it neglects small classes. The tree is weakest. All three beat chance, which is about 0.067 for 15 classes, but they are far from usable. Training and test scores are close, so the models underfit. The limit is in the features, not the model.

### 8. Where the model fails (1:00)
The confusion matrix shows that the errors make musical sense. Ambient, classical and metal work best because they sit at the extremes: very quiet and acoustic, or very loud. Rock, blues, latin and pop are hardly recognised. Classical is confused with ambient, punk with metal, and rock is spread over punk, country and metal. Those genres are defined by culture and style more than by loudness or energy.

### 9. Clustering approach (0:45)
For clustering I used all 102,872 tracks of all 114 genres, standardised, without the label. PCA shows the structure: the first axis runs from acoustic and calm to loud and energetic. But two components explain only 32 % of the variance, and the plot shows one big cloud rather than separate groups. I then ran K-Means for k from 2 to 15.

### 10. Choosing k (1:00)
The elbow curve has no clear bend. The silhouette is highest at k = 3, but three clusters are far too coarse for 114 genres; they basically split quiet from loud. Among the more detailed solutions, the silhouette has a local peak at k = 9. From k = 12 on, clusters with 0.1 % of the tracks appear, which means over-splitting. So I chose k = 9. Note that all silhouettes are below 0.21, so the data has no strong natural groups.

### 11. What the clusters are (1:00)
The cluster centroids are easy to interpret. Cluster 8 is spoken word, 81 % comedy. Cluster 6 is quiet acoustic-instrumental music like new-age, ambient and sleep. Cluster 0 is long instrumental electronic music, mainly techno. Cluster 2 contains live recordings, and cluster 1 explicit tracks. Clusters 3 and 4, the two biggest, differ only in major versus minor mode. That is an artefact of a binary feature, which is why I also tried acoustic-only features.

### 12. Clusters vs genres (0:45)
Compared with genres afterwards, the Adjusted Rand Index is 0.015, essentially random agreement, and the NMI is 0.151. Outside the comedy cluster, no genre makes up more than 11.8 % of a cluster. Using only acoustic features gives similar values. The clusters are sound types that cut across genres.

### 13. Limitations & next steps (0:45)
The labels come from playlists and overlap, and removing ambiguous songs removes the hardest cases. I could only detect exact duplicates. The 14 features miss timbre, lyrics and language. And I did not tune the models or use cross-validation. Next steps: cross-validation and tuning, ensemble models, richer audio features, treating genre as multi-label, and other clustering methods.

### 14. Conclusion (0:45)
To answer the question: acoustic features separate genres only at the extremes. The best classifier reaches a macro-F1 of 0.331, and clusters agree with genres at an ARI of 0.015. Genre is only partly an acoustic property.

### 15. Questions (1:00)
Thank you. I'm happy to take questions.
