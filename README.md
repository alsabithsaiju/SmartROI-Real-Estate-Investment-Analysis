# 🏠 SmartROI – Real Estate Investment Decision System

**A Data Mining-Based Real Estate Investment Decision Support System**

SmartROI is a machine learning-based application designed to support real estate investment decisions through data-driven property valuation and renovation analysis.

The system uses **Random Forest Regression** to predict residential property prices and simulates renovation-related improvements to estimate their potential impact on property value, profit/loss, and Return on Investment (ROI).

## 🎯 Project Objectives

- Predict residential property prices using machine learning.
- Simulate renovation-related improvements to property features.
- Compare predicted property values before and after renovation.
- Estimate total investment based on purchase price and renovation budget.
- Calculate potential profit/loss and Return on Investment (ROI).
- Provide an interactive platform for exploring real estate investment scenarios.

## ✨ Key Features

- **Property Price Prediction:** Estimates residential property prices using a trained Random Forest Regression model.
- **Renovation Simulation:** Simulates improvements across six selected property quality features.
- **Before-and-After Comparison:** Compares predicted property values before and after renovation.
- **Investment Analysis:** Calculates total investment, estimated profit/loss, and ROI.
- **Investment Recommendation:** Provides an estimated investment outcome based on the calculated ROI.
- **Interactive Dashboard:** Presents property information, predictions, and financial results through a Streamlit interface.

## 📸 Application Screenshots

### 1. Main Dashboard
The main interface of SmartROI, providing an overview of the real estate investment decision system.

![SmartROI Dashboard](assets/dashboard.png)

### 2. Renovation Simulation
Allows users to explore property quality improvements and simulate their potential impact on estimated property value.

![Renovation Simulation](assets/renovation.png)

### 3. Property Price Prediction
Displays the predicted residential property value based on the selected property characteristics.

![Property Price Prediction](assets/prediction.png)

### 4. Data Visualization and Analysis
Visualizes property-related data and model insights to support better understanding of housing characteristics and investment scenarios.

![SmartROI Graph](assets/graph.png)

## ⚙️ Project Workflow

1. **Data Collection:** Loads the Ames Housing dataset containing historical residential property information.
2. **Data Preprocessing:** Handles duplicate records, unnecessary identifiers, and missing values.
3. **Model Training:** Trains a Random Forest Regression model using an 80:20 training/testing split.
4. **Model Evaluation:** Evaluates the model using MAE, RMSE, and R² metrics.
5. **Property Input:** Collects property characteristics and investment details.
6. **Renovation Simulation:** Allows users to modify selected renovation-related property quality features.
7. **Price Prediction:** Estimates property values before and after simulated improvements.
8. **ROI Analysis:** Calculates total investment, estimated profit/loss, and ROI to support investment decisions.

## 🧠 Machine Learning Approach

**Algorithm:** Random Forest Regression

The model is trained using historical housing data to predict residential property sale prices based on various property characteristics.

**Model Configuration:**
- Number of estimators: 200
- Training/testing split: 80:20
- Random state: 42
- Numerical missing-value handling: Median Imputation
- Categorical missing-value handling: Most-Frequent Imputation
- Categorical encoding: One-Hot Encoding

The preprocessing and prediction stages are integrated using Scikit-learn Pipeline and ColumnTransformer.

**Model Evaluation Metrics:**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

A median-based Dummy Regressor is also implemented as a baseline for comparison.

## 💰 ROI Calculation

SmartROI estimates investment returns using the following formulas:

**Total Investment**

Purchase Price + Renovation Budget

**Estimated Profit/Loss**

Predicted Property Value After Renovation − Total Investment

**Estimated ROI**

(Estimated Profit / Total Investment) × 100

The application classifies the estimated outcome as potentially profitable, potential loss, or break-even based on the calculated ROI.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and model evaluation |
| Random Forest Regression | Property price prediction |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Google Colab | Development environment |

## 📊 Dataset

**Dataset:** Ames Housing Dataset

The project uses historical residential housing data associated with the Kaggle competition:

[House Prices: Advanced Regression Techniques – Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

The application retrieves a CSV copy from:

[GitHub – Ames Housing Dataset](https://github.com/emanrao/AmesHousing)

The dataset contains property characteristics such as:

- Property location and neighborhood
- Living area and lot area
- Year built
- Overall property quality
- Bedrooms and bathrooms
- Basement characteristics
- Garage features
- Kitchen and exterior quality

**Target Variable:** `SalePrice`

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/SmartROI-Real-Estate-Investment-Analysis.git
```

### 2. Navigate to the project directory

```bash
cd SmartROI-Real-Estate-Investment-Analysis
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

The dataset and trained model are generated automatically if they are not already available.

## 👥 Team Members

- Alsabith Saiju
- Lekshmi Prasad
- Rohan Anoop
- Sharon Anna John

## ⚠️ Limitations

- Predictions are based on historical Ames Housing data and may not reflect current real estate market values.
- Property features not directly provided by the user are assigned typical dataset values.
- Renovation simulation covers selected property quality features rather than all possible renovation expenses.
- ROI calculations do not account for taxes, transaction fees, financing costs, or holding costs.
- The application is intended for educational and decision-support purposes and does not guarantee investment outcomes.
