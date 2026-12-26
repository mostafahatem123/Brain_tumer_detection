# Brain Tumor MRI Classification

A Convolutional Neural Network (CNN) that classifies brain MRI images into four classes: **glioma**, **meningioma**, **pituitary tumor**, or **no tumor**.

> This is an educational project. It is **not** a medical diagnosis tool.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar (Kaggle), 7,200 images. The dataset is not included in this repository.

The original `Training` and `Testing` folders are merged and re-split:

| Set | Share | Images |
| --- | --- | --- |
| Train | 70% | 5,040 |
| Validation | 10% | 720 |
| Test | 20% | 1,440 |

## Preprocessing

- Resize to 150×150 pixels
- Scale pixel values to the range 0–1
- One-hot encode the labels

## Model

| Layer | Details |
| --- | --- |
| Conv2D + MaxPooling | 16 filters, 3×3, ReLU |
| Conv2D + MaxPooling | 64 filters, 3×3, ReLU |
| Conv2D + MaxPooling | 128 filters, 3×3, ReLU |
| Flatten + Dense | 512 units, ReLU |
| Output | 4 units, Softmax |

Training: Adam optimizer, categorical cross-entropy, batch size 32, 10 epochs.

## Results

**Test accuracy: 93%** (macro F1-score: 0.93)

| Class | Precision | Recall | F1-score |
| --- | --- | --- | --- |
| Glioma | 0.91 | 0.92 | 0.91 |
| Meningioma | 0.88 | 0.92 | 0.90 |
| No tumor | 0.99 | 0.92 | 0.95 |
| Pituitary | 0.96 | 0.98 | 0.97 |

## Limitations

- The model overfits: training accuracy is about 99%, validation accuracy about 93–95%.
- Duplicate images are not removed before the data is re-split, so the test accuracy may be optimistic.
- Tested on one dataset only.

## Future Work

Dropout, data augmentation, early stopping, and transfer learning (for example EfficientNet).

## How to Run

1. Upload `brain-tumor-mri-classification.ipynb` to Kaggle.
2. Add the dataset above as an input and enable the GPU.
3. Check that the dataset path in the notebook matches the path Kaggle shows.
4. Run all cells.

The notebook was originally run with TensorFlow 2.6.4. The ROC curve uses `scikit-plot`, which may fail with newer versions of SciPy.

## Tech Stack

Python, TensorFlow/Keras, OpenCV, NumPy, Scikit-learn, Matplotlib, Seaborn
