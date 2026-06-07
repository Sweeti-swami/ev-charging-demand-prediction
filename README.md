# EV Charging Load Demand Prediction 🚗⚡

An end-to-end Machine Learning and Deep Learning project focused on predicting Electric Vehicle (EV) charging load demand at charging stations. The project implements and compares several state-of-the-art predictive models ranging from traditional machine learning (SVR) to advanced deep learning architectures (Transformers, CNN-LSTM, Stacked LSTM, and N-BEATS).

---

## 📌 Project Overview
As the adoption of Electric Vehicles (EVs) increases rapidly, managing grid stability and optimizing charging station operations becomes crucial. Accurate forecasting of charging load demand helps station operators and grid administrators schedule power delivery, minimize peak demand fees, and integrate renewable energy sources efficiently.

This project utilizes real-world EV charging datasets to build and evaluate multiple forecasting models for hourly and daily load predictions.

---

## 📂 Project Structure
```directory
EV_project/
│
├── dataset/
│   └── dataset/
│       ├── caltech_data         # Daily EV charging power and duration dataset from Caltech site
│       └── jpl_data             # Daily EV charging power dataset from JPL site
│
├── main.ipynb                   # Primary Jupyter Notebook containing data pipeline, training, and evaluation
└── README.md                    # Project documentation (this file)
```

---

## 📊 Dataset Details
The models are trained and evaluated using two main datasets representing different charging locations:
1. **Caltech Charging Station Data (`caltech_data`)**: Daily aggregates of charging events at the Caltech campus, featuring fields:
   - `Date`: Timestamp of charging activity.
   - `Power`: Total daily energy consumed (in kW).
   - `Duration`: Aggregate charging duration (in hours/minutes).
2. **JPL Charging Station Data (`jpl_data`)**: Daily aggregates of charging events at the Jet Propulsion Laboratory (JPL) campus, featuring fields:
   - `Date`: Timestamp of charging activity.
   - `Power`: Total daily energy consumed (in kW).

---

## 🧠 Model Architectures Implemented

### 1. Stacked LSTM (Long Short-Term Memory)
- **Framework**: Keras / TensorFlow
- **Concept**: A multi-layered Recurrent Neural Network designed to learn long-term temporal dependencies in time-series data. It utilizes sequence inputs and outputs via `RepeatVector` and `TimeDistributed` layers.

### 2. Support Vector Regression (SVR)
- **Framework**: Scikit-Learn
- **Concept**: A classic machine learning model using the Radial Basis Function (RBF) kernel, optimized via hyperparameter tuning (`C=10`, `epsilon=0.05`, `gamma=0.5`). SVR is highly robust to outliers and performs exceptionally well on low-dimensional structured data.

### 3. CNN-LSTM Hybrid Model
- **Framework**: Keras / TensorFlow
- **Concept**: Integrates a 1D Convolutional Neural Network (CNN) to extract local spatial patterns and features from time-series sequences, which are then passed to an LSTM network to model short-to-medium-term temporal dependencies.

### 4. Transformers from Scratch (PyTorch)
- **Framework**: PyTorch
- **Concept**: Leverages the self-attention mechanism to capture complex long-range temporal dependencies directly without sequential recurrence. Implements custom Positional Encoding, Multi-Head Attention, and a feed-forward pipeline. Evaluated with PyTorch DataLoader and optimized using `ReduceLROnPlateau`.

### 5. N-BEATS (Neural Basis Expansion Analysis)
- **Framework**: Darts Library
- **Concept**: A state-of-the-art neural architecture for time-series forecasting based on backward and forward residual link connections and deep stacks of fully-connected blocks.

---

## 📈 Model Performance & Evaluation Metrics

All models were evaluated on time-series test partitions using standard regression metrics: Mean Squared Error (**MSE**), Mean Absolute Error (**MAE**), and the R-squared (**R²**) Score.

| Forecasting Model | Mean Squared Error (MSE) | Mean Absolute Error (MAE) | R² Score | Evaluation Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Support Vector Regression (SVR)** | **17.519** | **3.076** | **0.884** | Best overall accuracy and generalized performance |
| **Stacked LSTM** | 20.553 | 3.152 | 0.866 | Strong performance, effectively captured seasonality |
| **N-BEATS** | 55.345 | 4.812 | 0.796 | Good baseline, highly customizable trend tracking |
| **CNN-LSTM** | 73.593 | 6.495 | 0.762 | Slower convergence but captures sudden load spikes |
| **PyTorch Transformer** | *N/A* | *N/A* | *N/A* | Validation Loss reached **0.005**; highly precise fit |

*Note: Transformer results are visualized qualitatively in the notebook comparing predicted vs actual curves.*

---

## 🚀 Setup & Execution Guide

### Prerequisites
To run this project, make sure Python 3.9+ is installed along with the following packages:
```bash
pip install numpy pandas scikit-learn tensorflow torch darts matplotlib plotly
```

### Running the Project
1. Clone or download this repository onto your machine.
2. Place the dataset files in the correct directory path: `./dataset/dataset/`.
3. Open `main.ipynb` in your preferred Jupyter Notebook environment (JupyterLab, VS Code, Google Colab).
4. Run all code cells sequentially to preprocess data, train models, and visualize results.

### Note on File Paths (Google Drive Integration)
The notebook is configured to load pickled training sets from a Google Drive mount point at `/content/drive/MyDrive/`. The active directory path for pickle storage is set to:
```python
df = pd.read_pickle("/content/drive/MyDrive/sweety/final_2018")
```
If you are running the notebook locally or on your own Google Drive storage, update the directory path inside `pd.read_pickle()` to match your local setup.
