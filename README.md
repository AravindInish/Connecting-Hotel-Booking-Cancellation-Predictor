# 🏨 Hotel Booking Cancellation Prediction

<p align="center">

<img src="https://img.shields.io/badge/Deep%20Learning-TensorFlow-orange?style=for-the-badge&logo=tensorflow" />
<img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" />
<img src="https://img.shields.io/badge/Keras-Neural%20Network-red?style=for-the-badge&logo=keras" />
<img src="https://img.shields.io/badge/Accuracy-87.11%25-success?style=for-the-badge" />
<img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit" />

</p>

<p align="center">
  <b>🧠 A Deep Learning system for predicting whether a hotel reservation is likely to be cancelled.</b>
</p>

<p align="center">
  Turning booking information into actionable cancellation predictions using <b>TensorFlow + Keras + Streamlit</b>.
</p>

---

## 🌟 Project Overview

Hotel cancellations create uncertainty for revenue management, room allocation, staffing, and operational planning.

This project builds an **end-to-end Deep Learning pipeline** that learns patterns from historical hotel reservation data and predicts whether a booking will be cancelled.

### 🎯 Objective

Given customer and reservation attributes, predict:

```text
0 → Booking will NOT be cancelled
1 → Booking will be cancelled
```

The model treats `is_canceled` as the binary target variable.

---

# 🚀 What This Project Does

```text
📊 Historical Booking Data
          │
          ▼
🧹 Data Cleaning
          │
          ▼
🔍 Feature Analysis
          │
          ▼
⚙️ Feature Engineering
          │
          ├───────────────┐
          ▼               ▼
   Numerical Data    Categorical Data
          │               │
          ▼               ▼
   StandardScaler    OneHotEncoder
          │               │
          └───────┬───────┘
                  ▼
          🧩 258 Features
                  │
                  ▼
         ✂️ Train / Test Split
                  │
                  ▼
       🧠 Deep Neural Network
                  │
          ┌───────┴───────┐
          ▼               ▼
     Training         Validation
          │               │
          └───────┬───────┘
                  ▼
             📈 Evaluation
                  │
                  ▼
          🔮 Cancellation
             Prediction
                  │
                  ▼
          🌐 Streamlit App
```

---

# 🧠 Model Architecture

The project uses a fully connected **Artificial Neural Network (ANN)** built with TensorFlow/Keras.

```text
                         INPUT
                           │
                           ▼
                  ┌─────────────────┐
                  │  258 Features   │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Dense Layer     │
                  │ 128 Neurons     │
                  │ ReLU            │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Dropout         │
                  │ 30%             │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Dense Layer     │
                  │ 64 Neurons      │
                  │ ReLU            │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Dropout         │
                  │ 30%             │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Dense Layer     │
                  │ 32 Neurons      │
                  │ ReLU            │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Dropout         │
                  │ 30%             │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Output Layer    │
                  │ 1 Neuron        │
                  │ Sigmoid         │
                  └────────┬────────┘
                           │
                           ▼
                  🎯 Cancellation
                    Probability
```

### 🔢 Network Configuration

| Layer      | Configuration       |
| ---------- | ------------------- |
| Input      | 258 features        |
| Dense 1    | 128 neurons + ReLU  |
| Dropout    | 30%                 |
| Dense 2    | 64 neurons + ReLU   |
| Dropout    | 30%                 |
| Dense 3    | 32 neurons + ReLU   |
| Dropout    | 30%                 |
| Output     | 1 neuron + Sigmoid  |
| Optimizer  | Adam                |
| Loss       | Binary Crossentropy |
| Metric     | Accuracy            |
| Parameters | 43,521              |

## The implemented Keras model contains **43,521 trainable parameters**.

# 📊 Dataset

The project uses the **Hotel Booking Demand** dataset downloaded through KaggleHub.

```text
Dataset
│
├── 🏨 Hotel information
├── 📅 Arrival information
├── 👥 Guest information
├── 💳 Booking information
├── 🛏️ Room information
├── 💰 Pricing information
├── 📋 Customer history
└── 🎯 Cancellation status
```

### Dataset Statistics

| Property             |       Value |
| -------------------- | ----------: |
| Records              | **119,390** |
| Original Features    |      **32** |
| Numerical Features   |      **16** |
| Categorical Features |      **12** |
| Processed Features   |     **258** |
| Training Samples     |  **95,512** |
| Testing Samples      |  **23,878** |

The notebook confirms 119,390 records and 32 original columns.

---

# 🧹 Data Preprocessing

Data quality is critical before feeding structured data into a neural network.

## 1️⃣ Missing Value Analysis

Missing values were found primarily in:

```text
company     → 112,593
agent       → 16,340
country     → 488
children    → 4
```

### 🔧 Imputation Strategy

```text
company   → 0
agent     → 0
country   → "Unknown"
children  → Mode
```

After imputation:

```text
✅ No missing values
```

---

# 🛡️ Data Leakage Prevention

Two columns were intentionally removed before training:

```text
reservation_status
reservation_status_date
```

### Why?

`reservation_status` can directly reveal the outcome of the reservation and therefore introduce **target leakage**.

```text
❌ reservation_status
        │
        └── Too closely related to outcome

✅ is_canceled
        │
        └── Prediction Target
```

The notebook explicitly removes both columns before separating features and labels.

---

# ⚙️ Feature Processing Pipeline

The project uses Scikit-learn's `ColumnTransformer`.

```text
                    RAW FEATURES
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
        Numerical Data       Categorical Data
              │                     │
              ▼                     ▼
       StandardScaler        OneHotEncoder
              │                     │
              └──────────┬──────────┘
                         ▼
                  Processed Matrix
                         │
                         ▼
                    119,390 × 258
```

### Numerical Features

Standardization is performed using:

```python
StandardScaler()
```

### Categorical Features

Categorical variables are converted using:

```python
OneHotEncoder(handle_unknown='ignore')
```

This produces a final feature representation of:

```text
119,390 × 258
```

---

# ✂️ Train / Test Strategy

The dataset is divided using a stratified split:

```text
                    119,390 Samples
                          │
              ┌───────────┴───────────┐
              │                       │
              ▼                       ▼
        🧠 Training               🧪 Testing
        95,512                    23,878
          80%                       20%
```

The split uses:

```python
test_size=0.2
random_state=42
stratify=y
```

---

# 🧠 Training Pipeline

```text
              TRAINING DATA
                    │
                    ▼
             Forward Pass
                    │
                    ▼
             Neural Network
                    │
                    ▼
             Sigmoid Output
                    │
                    ▼
          Binary Crossentropy
                    │
                    ▼
             Backpropagation
                    │
                    ▼
              Adam Optimizer
                    │
                    ▼
              Weight Update
                    │
                    ▼
               Next Epoch
```

### Training Configuration

```text
Epochs       → 10
Batch Size   → 32
Validation   → 20% of training data
Optimizer    → Adam
Loss         → Binary Crossentropy
Metric       → Accuracy
```

---

# 📈 Model Performance

The model achieved:

<div align="center">

| Metric           |     Result |
| ---------------- | ---------: |
| 🎯 Test Accuracy | **87.11%** |
| 📉 Test Loss     | **0.2822** |
| 🧮 Parameters    | **43,521** |
| 🔄 Epochs        |     **10** |

</div>

The final evaluation in the notebook reports a test loss of **0.2822** and test accuracy of **0.8711**.

---

# 📊 Training Progress

The model tracks both training and validation metrics:

```text
Accuracy
   │
   │                 ╭────────────
   │             ╭───╯
   │         ╭───╯
   │     ╭───╯
   │─────╯
   └──────────────────────────────► Epochs


Loss
   │╲
   │ ╲
   │  ╲
   │   ╲____
   │        ╲____
   └──────────────────────────────► Epochs
```

The notebook generates training/validation accuracy and training/validation loss curves using Matplotlib.

---

# 🔮 Prediction Flow

Once the model is trained, a new booking can pass through the same preprocessing pipeline.

```text
👤 User enters booking details
              │
              ▼
        📋 Input Data
              │
              ▼
       ⚙️ Preprocessor
              │
              ▼
       🔢 258 Features
              │
              ▼
       🧠 Neural Network
              │
              ▼
        Sigmoid Output
              │
              ▼
     ┌────────┴────────┐
     │                 │
     ▼                 ▼
  Low Risk          High Risk
     │                 │
     ▼                 ▼
🟢 Not Cancelled   🔴 Cancelled
```

---

# 🌐 Streamlit Application

The project also includes a Streamlit-based prediction interface.

```text
                 🌐 STREAMLIT UI
                       │
                       ▼
              📝 Booking Form
                       │
                       ▼
              ⚙️ Preprocessing
                       │
                       ▼
              🧠 Trained Model
                       │
                       ▼
               🔮 Prediction
                       │
                       ▼
             📊 User-Friendly
                  Result
```

The notebook saves the trained Keras model and preprocessing artifacts for use by the application.

### Saved Artifacts

```text
📦 Model
├── hotel_booking_cancellation_model.keras
├── preprocessor.joblib
├── numerical_features.joblib
└── categorical_features.joblib
```

The notebook explicitly saves these artifacts using Keras and Joblib.

---

# 🏗️ End-to-End System Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                     HOTEL BOOKING DATA                      │
│                       119,390 Records                       │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    DATA PREPROCESSING                       │
│                                                             │
│  Missing Values → Feature Selection → Leakage Prevention   │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   FEATURE TRANSFORMATION                    │
│                                                             │
│   Numerical → StandardScaler                               │
│   Categorical → OneHotEncoder                              │
│                                                             │
│                 258 Processed Features                      │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   DEEP LEARNING MODEL                       │
│                                                             │
│              258 → 128 → 64 → 32 → 1                       │
│                                                             │
│             ReLU + Dropout + Sigmoid                       │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                       PREDICTION                            │
│                                                             │
│           Cancellation Probability / Class                 │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                     STREAMLIT APP                           │
│                                                             │
│                 Interactive Prediction UI                   │
└─────────────────────────────────────────────────────────────┘
```

---

# 🛠️ Tech Stack

| Technology      | Purpose                      |
| --------------- | ---------------------------- |
| 🐍 Python       | Core programming             |
| 🐼 Pandas       | Data manipulation            |
| 🔢 NumPy        | Numerical computing          |
| 📊 Matplotlib   | Visualization                |
| 🧪 Scikit-learn | Preprocessing & splitting    |
| 🧠 TensorFlow   | Deep Learning                |
| 🔥 Keras        | Neural Network API           |
| 🌐 Streamlit    | Web application              |
| 💾 Joblib       | Saving preprocessing objects |
| ☁️ KaggleHub    | Dataset acquisition          |

---

# 📁 Recommended Repository Structure

```text
hotel-booking-cancellation/
│
├── 📓 Hotel_booking_demand.ipynb
│
├── 🧠 hotel_booking_cancellation_model.keras
├── ⚙️ preprocessor.joblib
├── 🔢 numerical_features.joblib
├── 🏷️ categorical_features.joblib
│
├── 🌐 app.py
├── 📋 requirements.txt
│
├── 📊 assets/
│   ├── architecture.png
│   ├── workflow.png
│   └── training-curves.png
│
└── 📖 README.md
```

---

# ⚡ Getting Started

## 1️⃣ Clone the Repository

```bash
git clone <your-repository-url>
cd hotel-booking-cancellation
```

## 2️⃣ Install Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow keras streamlit joblib kagglehub
```

Or:

```bash
pip install -r requirements.txt
```

## 3️⃣ Run the Notebook

Open:

```text
Hotel_booking_demand.ipynb
```

You can execute it using:

* Google Colab
* Jupyter Notebook
* JupyterLab

## 4️⃣ Run the Streamlit Application

```bash
streamlit run app.py
```

Then open the local Streamlit URL displayed in your terminal.

---

# 🎯 Business Applications

This model can support:

### 🏨 Hotel Revenue Management

Identify potentially risky bookings before arrival.

### 📅 Capacity Planning

Improve room availability planning.

### 💰 Revenue Optimization

Reduce uncertainty caused by unexpected cancellations.

### 👥 Customer Segmentation

Understand booking patterns associated with cancellation behaviour.

### ⚡ Operational Decision Making

Provide an additional predictive signal for hotel management.

---

# 💡 Key Learnings

This project demonstrates an end-to-end Machine Learning / Deep Learning workflow:

```text
📥 Data Collection
      ↓
🧹 Data Cleaning
      ↓
🔎 Exploratory Analysis
      ↓
⚙️ Feature Engineering
      ↓
🔢 Encoding & Scaling
      ↓
✂️ Train/Test Split
      ↓
🧠 Neural Network Design
      ↓
🏋️ Model Training
      ↓
📈 Evaluation
      ↓
💾 Model Serialization
      ↓
🌐 Deployment Interface
```

---

# 🚀 Future Improvements

The current model provides a strong baseline, but there is significant room to take it further.

### 🔥 Potential Enhancements

* [ ] Hyperparameter optimization
* [ ] Early stopping
* [ ] Learning-rate scheduling
* [ ] Class-weight optimization
* [ ] ROC-AUC evaluation
* [ ] Precision / Recall / F1-score
* [ ] Confusion matrix
* [ ] SHAP explainability
* [ ] Better date-based feature engineering
* [ ] Experiment with embedding layers for categorical features
* [ ] Compare ANN against XGBoost / LightGBM
* [ ] Containerize with Docker
* [ ] Deploy Streamlit application
* [ ] Add model monitoring

---

# ⚠️ Important Implementation Note

The notebook currently uses `inplace=True` while imputing missing values, which produces a pandas `FutureWarning` in the execution environment. For production code, assignments such as:

```python
df["company"] = df["company"].fillna(0)
```

are preferable.

Also, the notebook contains an **ngrok authentication token** in one cell. Do **not** commit that token to GitHub. Revoke/rotate it if it is a real credential and move secrets into environment variables.

---

# 📜 Project Status

```text
🟢 Data Pipeline       → Completed
🟢 Preprocessing       → Completed
🟢 Deep Learning       → Completed
🟢 Model Evaluation    → Completed
🟢 Model Serialization → Completed
🟢 Streamlit UI        → Implemented
🟡 Production Deploy   → Future Enhancement
```

---

# 👨‍💻 Author

<p align="center">

<b>Aravind</b>

<br>

Student • AI/ML • Deep Learning • Software Development

<br><br>

⭐ If you found this project useful, consider giving the repository a star!

</p>

---

# ⭐ Support

If this project helped you understand **Deep Learning for structured/tabular data**, feel free to:

⭐ Star the repository
🍴 Fork the project
🐛 Open an issue
💡 Suggest an improvement

---

<p align="center">

### 🧠 From Raw Booking Data → Neural Networks → Intelligent Predictions

<b>Built with Python, TensorFlow & Keras ❤️</b>

</p>
