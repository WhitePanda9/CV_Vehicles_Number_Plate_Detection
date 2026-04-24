# 🚗 Intelligent Number Plate Recognition System (ALPR)

## 📌 Project Overview

This project implements an **end-to-end Automatic License Plate Recognition (ALPR) system** using a hybrid approach that combines:

- Classical Computer Vision techniques
- Deep Learning (CNN-based feature learning)
- OCR for text extraction
- Interactive UI for visualization

The system detects and extracts number plates from vehicle images and provides insights for parking management.

---

## 🎯 Objectives

- Detect number plate regions from vehicle images
- Extract and recognize characters from plates
- Compare different computer vision techniques
- Build an interactive UI for demonstration
- Analyze system performance under real-world conditions

---

## 🗂️ Project Structure

```
ALPR_Project/
│
├── data/
│   ├── raw/                 # Original dataset (Kaggle)
│   ├── processed/           # Preprocessed images
│
├── models/
│   ├── autoencoder.pth      # Trained CNN model
│
├── src/
│   ├── preprocessing.py     # Image loading & resizing
│   ├── segmentation.py      # Threshold, edge, contour detection
│   ├── corner_detection.py  # Harris corner detection
│   ├── ocr.py               # EasyOCR integration
│   ├── model.py             # CNN Autoencoder model
│
├── ui/
│   ├── app.py               # Streamlit UI
│
├── notebooks/
│   ├── training.ipynb       # Model training
│
├── outputs/
│   ├── results/             # Output images/screenshots
│
├── requirements.txt
├── README.md
```

---

## ⚙️ Installation

### 1. Create Virtual Environment

```bash
python -m venv alpr_env
alpr_env\Scripts\activate   # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📥 Dataset

Dataset used:
👉 https://www.kaggle.com/datasets/dataclusterlabs/indian-number-plates-dataset

### Download using Kaggle API:

```bash
kaggle datasets download -d dataclusterlabs/indian-number-plates-dataset
unzip indian-number-plates-dataset.zip
```

---

## 🧠 Methodology

### 1. Data Preprocessing

- Image resizing and normalization
- Data augmentation (rotation, brightness, blur)

### 2. Segmentation Techniques

- Thresholding
- Edge Detection (Canny)
- Contour Detection

### 3. Feature Extraction

- Harris Corner Detection

### 4. Model (Learning Component)

- CNN-based Autoencoder for feature learning

### 5. Text Recognition

- EasyOCR for extracting plate numbers

---

## 🖥️ User Interface

The project includes a **Streamlit-based UI** where users can:

- Upload an image
- Select processing method:
  - Thresholding
  - Edge Detection
  - Contour Detection
  - Harris Corner Detection
  - OCR

- View results instantly

### Run UI:

```bash
streamlit run ui/app.py
```

---

## 📊 Results

The system demonstrates:

- Plate localization using classical CV
- Feature detection via corner detection
- OCR-based text extraction

⚠️ Note:
Due to lack of labeled data, deep learning-based recognition is limited. OCR is used for final text extraction.

---

## ⚠️ Challenges

- Illumination variations (shadow, brightness)
- Background clutter (car textures, noise)
- Tilted or blurred plates
- Lack of annotated dataset

---

## 💡 Key Insights

- Adaptive thresholding performs better under varying lighting
- Harris corner detection provides stable structural features
- OCR improves real-world usability
- Classical CV alone is not robust → hybrid approach is better

---

## 🚀 Future Improvements

- Use YOLO for robust plate detection
- Train CRNN/Transformer for sequence recognition
- Add real-time video processing
- Integrate vehicle tracking (DeepSORT)
- Deploy using FastAPI + Docker

---

## 🛠️ Technologies Used

- Python
- OpenCV
- PyTorch
- EasyOCR
- Streamlit
- NumPy, Matplotlib

---

## 📌 Conclusion

This project demonstrates a **hybrid ALPR system** combining classical computer vision and modern deep learning approaches. It highlights both the strengths and limitations of each method and provides a strong foundation for real-world intelligent parking systems.

---

## 👨‍💻 Author

**Vinayak Prabhakar Pawara**
BTech CSE (AI-ML)
Pimpri Chinchwad College of Engineering

---
