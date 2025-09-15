# Wine Quality Classifier (Random Forest)

This project trains a Random Forest model to classify red wines as GOOD (quality ≥ 7) or POOR (quality < 7), evaluates the model with multiple metrics, and provides a Streamlit app for interactive predictions.

## Project Files
- `wine_rf.py` — Training script and example prediction (also used as the Streamlit app entry if you run with Streamlit)
- `evaluate_model.py` — Loads saved model and scaler and prints detailed metrics
- `winequality-red.csv` — Dataset (semicolon-separated)
- `rf_wine_model.pkl` — Saved Random Forest model (created after training)
- `scaler.pkl` — Saved `StandardScaler` (created after training)

## Prerequisites
- Python 3.8+
- Install dependencies:

```powershell
pip install pandas scikit-learn streamlit
```

## Dataset Note (Important)
The file `winequality-red.csv` uses a semicolon delimiter. The code loads it using:

```python
df = pd.read_csv("winequality-red.csv", sep=';')
```

## Train the Model
Runs training, prints accuracy and report, and saves the model and scaler.

```powershell
python wine_rf.py
```

Outputs:
- `rf_wine_model.pkl`
- `scaler.pkl`

## Evaluate the Model (More Metrics)
Prints classification and probability-based metrics (Accuracy, Precision, Recall, F1, ROC-AUC, MSE, RMSE, R²).

```powershell
python evaluate_model.py
```

## Run the Streamlit App
Start the interactive UI in your browser.

```powershell
streamlit run wine_rf.py
```
Open `http://localhost:8502` (or the URL shown in the terminal).

## Example: GOOD Quality Wine Inputs
Use these values in the app to likely get a GOOD prediction:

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

More real samples from the dataset (quality = 7):

- Sample A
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

- Sample B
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

## Metrics Explained
- `Accuracy` — Overall correctness
- `Precision` — How often predicted GOOD is actually GOOD
- `Recall` — How many actual GOOD are found
- `F1` — Balance of precision and recall
- `ROC-AUC` — Discrimination ability between classes (probability-based)
- `MSE/RMSE` — Error between predicted probabilities and true labels
- `R²` — Variance explained by predicted probabilities

## Troubleshooting
- `KeyError: 'quality'` when loading CSV: Ensure `sep=';'` is used.
- `ModuleNotFoundError: No module named 'streamlit'`: Install via `pip install streamlit`.
- Metrics differ run to run: Set `random_state=42` in `train_test_split` and the classifier.

## License
This project uses the open Wine Quality dataset. Use responsibly for learning and experimentation.
