
# Bitcoin Price Prediction using LSTM

## 📌 Project Overview

This project predicts Bitcoin's next-day closing price using a Long Short-Term Memory (LSTM) neural network.

The model learns patterns from historical Bitcoin closing prices and uses the previous 60 days of data to predict the following day's price.

## 🎯 Objective

To build a time-series forecasting model that can learn historical Bitcoin price patterns and predict future closing prices.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- TensorFlow / Keras
- Scikit-learn
- Matplotlib
- LSTM

## 📊 Dataset

The dataset contains historical daily Bitcoin market data from 2010 to 2024.

Features include:

- Open
- High
- Low
- Close
- Volume
- Market Cap

For this project, the **Close** price was used as the prediction target.

## 🔄 Project Workflow

1. Loaded the historical Bitcoin dataset.
2. Converted the date column to datetime format.
3. Sorted the data chronologically.
4. Checked and handled missing values.
5. Scaled closing prices using MinMaxScaler.
6. Created sequences using a 60-day sliding window.
7. Split the data chronologically into 80% training and 20% testing data.
8. Built an LSTM neural network.
9. Trained the model for 20 epochs.
10. Generated predictions on unseen test data.
11. Converted predictions back to the original Bitcoin price scale.
12. Evaluated the model using MAE, RMSE, and R².
13. Visualized actual versus predicted Bitcoin prices.

## 🧠 LSTM Model Architecture

- LSTM layer — 50 units
- Dropout — 20%
- LSTM layer — 50 units
- Dropout — 20%
- Dense layer — 25 units
- Output layer — 1 unit

Optimizer: **Adam**

Loss function: **Mean Squared Error**

## 📈 Model Performance

| Metric | Result |
|---|---:|
| MAE | $2,211.22 |
| RMSE | $2,569.32 |
| R² | 0.9734 |

The model achieved an R² score of **0.9734** on the test set.

## 📉 Visualizations

The notebook contains:

- Actual vs Predicted Bitcoin Price
- Training vs Validation Loss

## 🚀 Future Improvements

- Incorporate additional features such as trading volume and market indicators.
- Experiment with different sequence lengths.
- Compare LSTM with GRU and Transformer-based models.
- Use hyperparameter tuning to improve performance.
- Evaluate the model using additional time-series forecasting metrics.

## 👩‍💻 Author

Kaspa Neha Sree
