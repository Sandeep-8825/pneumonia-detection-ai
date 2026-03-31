# 🧠 Pneumonia Detection AI

A deep learning-based web application that detects **Pneumonia from Chest X-ray images** using a Convolutional Neural Network (CNN) with Transfer Learning and Explainable AI.

---

## 🚀 Features

* ✅ Classifies Chest X-rays as **Normal** or **Pneumonia**
* 🔥 Uses **MobileNetV2 (Transfer Learning)** for high accuracy
* 🧠 Integrated **Grad-CAM** for visual explanation of predictions
* 🌐 Interactive **Streamlit Web App**
* ⚡ Real-time image upload and prediction

---

## 🛠️ Tech Stack

* **Python**
* **TensorFlow / Keras**
* **OpenCV**
* **NumPy**
* **Streamlit**
* **Matplotlib**

---

## 📂 Project Structure

```
pneumonia-project/
│
├── model/
│   └── pneumonia_model.keras
├── app.py
├── requirements.txt
└── README.md
```

---

## 🧪 How It Works

1. User uploads a chest X-ray image
2. Image is preprocessed (resized & normalized)
3. CNN model predicts:

   * 🟢 Normal
   * 🔴 Pneumonia
4. Grad-CAM generates a heatmap showing **important regions** used by the model

---

## ▶️ Run Locally

### 1. Clone the repository

```
git clone https://github.com/YOUR_USERNAME/pneumonia-detection-ai.git
cd pneumonia-detection-ai
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Run the app

```
streamlit run app.py
```

---

## 📸 Demo

Upload an X-ray image to get:

* Prediction result
* Visual explanation (Grad-CAM heatmap)

---

## 📊 Model Details

* Architecture: **MobileNetV2**
* Type: Binary Classification
* Input Size: 224 × 224 × 3
* Output: Sigmoid (0 = Normal, 1 = Pneumonia)

---

## 💡 Future Improvements

* Improve model accuracy with fine-tuning
* Add multi-class classification (different lung diseases)
* Deploy on cloud (Streamlit Cloud / AWS)
* Add user authentication

---

## 👨‍💻 Author

**Sandeep Kumar**

---

## ⭐ Show Your Support

If you like this project, give it a ⭐ on GitHub!
