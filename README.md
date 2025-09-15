# Wine Quality Classifier with Random Forest

This project builds a machine learning model using Random Forest to classify red wines as **GOOD** (quality ≥ 7) or **POOR** (quality < 7). It includes scripts for training, evaluating with comprehensive metrics, and a Streamlit app for interactive predictions.

---

## 🗂 Project Structure

- **`wine_rf.py`** — Main script for training and predictions. Also serves as the entry point for the Streamlit app.
- **`evaluate_model.py`** — Loads the saved model and scaler, prints detailed performance metrics.
- **`winequality-red.csv`** — Dataset (semicolon-separated).
- **`rf_wine_model.pkl`** — Serialized Random Forest model (created after training).
- **`scaler.pkl`** — Serialized `StandardScaler` (created after training).

---

## 🛠 Prerequisites

- Python 3.8 or higher
- Required packages:
  
  ```shell
  pip install pandas scikit-learn streamlit
  ```

---

## 📊 Dataset Details

- The dataset file (`winequality-red.csv`) uses a **semicolon (`;`) delimiter**.
- When loading the file, use:

  ```python
  df = pd.read_csv("winequality-red.csv", sep=';')
  ```

---

## 🚀 Training the Model

Run the training script to build the model, print accuracy and classification report, and save the model/scaler:

```shell
python wine_rf.py
```

Outputs:
- `rf_wine_model.pkl`
- `scaler.pkl`

---

## 📈 Evaluating the Model

Generate a detailed metrics report (Accuracy, Precision, Recall, F1, ROC-AUC, MSE, RMSE, R²):

```shell
python evaluate_model.py
```

---

## 🖥️ Running the Streamlit App

Launch the interactive UI for wine quality prediction:

```shell
streamlit run wine_rf.py
```

Then open [http://localhost:8502](http://localhost:8502) or the URL shown in your terminal.

---

## 🏆 Example: GOOD Quality Wine Inputs

Try these sample inputs in the app for a likely "GOOD" prediction:

```json
{
  "fixed acidity": 7.9,
  "volatile acidity": 0.32,
  "citric acid": 0.51,
  "residual sugar": 2.0,
  "chlorides": 0.054,
  "free sulfur dioxide": 30,
  "total sulfur dioxide": 97,
  "density": 0.9956,
  "pH": 3.30,
  "sulphates": 0.73,
  "alcohol": 12.1
}
```

### More real samples from the dataset (quality = 7):

**Sample A**
- fixed acidity: 7.3
- volatile acidity: 0.65
- citric acid: 0
- residual sugar: 1.2
- chlorides: 0.065
- free sulfur dioxide: 15
- total sulfur dioxide: 21
- density: 0.9946
- pH: 3.39
- sulphates: 0.47
- alcohol: 10

**Sample B**
- fixed acidity: 7.8
- volatile acidity: 0.58
- citric acid: 0.02
- residual sugar: 2
- chlorides: 0.073
- free sulfur dioxide: 9
- total sulfur dioxide: 18
- density: 0.9968
- pH: 3.36
- sulphates: 0.57
- alcohol: 9.5

---

## 📚 Metrics Explained

- **Accuracy** — Overall proportion of correct predictions.
- **Precision** — Out of predicted GOOD, how many are truly GOOD.
- **Recall** — Out of actual GOOD, how many are detected.
- **F1 Score** — Harmonic mean of Precision and Recall.
- **ROC-AUC** — Measures ability to distinguish between classes (probability-based).
- **MSE/RMSE** — Error between predicted probabilities and true labels.
- **R² Score** — Proportion of variance explained by predictions.

---

## 🛠 Troubleshooting

- **KeyError: 'quality'** when loading CSV: Make sure you specify `sep=';'` in `pd.read_csv`.
- **ModuleNotFoundError: No module named 'streamlit'**: Install Streamlit with `pip install streamlit`.
- **Metrics differ between runs**: Set `random_state=42` in both `train_test_split` and the Random Forest classifier for reproducibility.

---

## 📝 License

This project uses the open Wine Quality dataset. Intended for educational and experimental use only.

---
