# StreetSpot: pothole detection with classical computer vision

Finds potholes in road images and grades their severity using handcrafted features and classical machine learning, with no deep learning.

![Candidate generation: threshold, closing, opening, contours](docs/images/pipeline.jpg)

## Problem
Road inspection by hand is slow. This mini-project tests how far an explainable, lightweight vision pipeline can go at spotting potholes.

## How it works

```mermaid
flowchart LR
  A[Road image] --> B[Grayscale + median blur<br/>OpenCV]
  B --> C[Threshold + morphological<br/>closing and opening]
  C --> D[Candidate contours]
  D --> E[Features: area, edge density,<br/>GLCM contrast, homogeneity, energy]
  E --> F[StandardScaler + Random Forest<br/>pothole or junk]
  F --> G[KMeans on area<br/>Minor / Moderate / Severe]
```

- **Data:** Kaggle *annotated-potholes-dataset* (PASCAL VOC boxes), 532 training and 133 test images.
- **Labels:** 6,820 candidate blobs, of which 739 are potholes and 6,081 are not.
- **Imbalance:** SMOTE oversampling to 6,081 per class.
- **Experiments:** unsupervised KMeans first, then a supervised Random Forest.

## Tech stack
Python, OpenCV, scikit-image (GLCM, LBP), scikit-learn 1.5.2, imbalanced-learn, NumPy, pandas, Matplotlib, joblib, Jupyter on Kaggle.

**Skills shown:** image preprocessing, morphology, feature engineering, class-imbalance handling.

## Run
1. Open `streetspot-fcv-miniproject (1).ipynb` on Kaggle.
2. Attach the *annotated-potholes-dataset*.
3. Run the cells in order.

## Results and limitations
- About 0.07 s per image (about 13.7 FPS) in the notebook's timing test on Kaggle.
- No held-out precision, recall or IoU is reported, so detection accuracy is not established. Qualitative results in the notebook include missed potholes.
- Next steps: evaluate on the test split, add richer features (HOG, colour, shape).

![Feature importances](docs/images/feature-importance.png)
