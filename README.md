# 🛡️ Image Forgery and Deepfake Detection using CNN

![Deepfake Detectors](https://img.shields.io/badge/Machine%20Learning-CNN-blue.svg) ![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange.svg) ![Status](https://img.shields.io/badge/Status-Final%20Year%20Project%20Ready-success)

## 📌 Objective
The primary aim of this project is to construct a **Convolutional Neural Network (CNN)** from scratch capable of distinguishing authentic imagery from tampered and synthesized media. 

## 🧠 Theory: Forgery vs Deepfakes
- **Image Forgery (Splicing):** The act of cropping segments from one image and manually overlaying them onto another (often creating hard digital boundaries or lighting anomalies).
- **Deepfakes:** Deep Learning algorithms (GANs/Autoencoders) that synthetically swap faces or generate completely novel frames seamlessly.

Our pipeline employs specialized Convolutional Blocks layered with **BatchNormalization** and strict **Dropout (0.5)** to learn the latent, invisible artifacts of these tampering vectors without overfitting the small sample scope.

---

## 🏗️ Model Architecture (CNN)
Derived using `tf.keras.Sequential`:
1. **Data Augmentation Layer** (Flip, Rotation, Translation)
2. **Conv2D Block 1:** 32 filters + BatchNorm + ReLU + MaxPool
3. **Conv2D Block 2:** 64 filters + BatchNorm + ReLU + MaxPool
4. **Conv2D Block 3:** 128 filters + BatchNorm + ReLU + MaxPool
5. **Dense Block:** 128 Softmax Neurons + Dropout (50%)
6. **Output Layer:** Softmax classifier predicting 3 classes:
   - `0` → Real Image
   - `1` → Forgery Detected
   - `2` → Deepfake Detected

---

## 🚀 How to Run the Project

It is recommended to run this within an integrated command-line environment or conda shell.

### 1. Install Dependencies
Ensure you are in the `deepfake_project` root directory:
```bash
cd deepfake_project
pip install -r requirements.txt
```

### 2. Standard Training & Evaluation
The project relies on a central command orchestrator. To train the architecture from scratch and automatically generate Loss/Accuracy graphs:
```bash
python main.py --train
```
*(Graphs will be saved to `outputs/graphs`)*

To fetch validation metrics without retraining:
```bash
python main.py --evaluate
```

### 3. Execution (The Final Demo) 🎤
Once the `best_model.h5` checkpoint is formally populated, execute the demonstration view. 
This script pulls three test cases from `demo/sample_inputs/` and runs a clean textual interpretation interface.

```bash
python main.py --demo
```

---

## 📊 Results & Visualization
Inside the `outputs/graphs/` directory, you will find:
- **`confusion_matrix.png`**: Heatmap detailing precision mappings.
- **`training_history_plots.png`**: Accuracy climbing curves.
- **`demo_results/results.txt`**: Presentation-ready text printouts.

*Designed as a clean, highly modular ecosystem corresponding to advanced Academic Software Engineering principles.*
