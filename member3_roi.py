# Member 3 - renovation simulator and ROI calculator
import numpy as np
import pandas as pd

# friendly labels for categorical values
QUALITY_LABELS = {
    "Po": "Poor (Po)",
    "Fa": "Fair (Fa)",
    "TA": "Average / Typical (TA)",
    "Gd": "Good (Gd)",
    "Ex": "Excellent (Ex)",
    "NA": "Not Available (NA)",
    "Unf": "Unfinished (Unf)",
    "RFn": "Rough Finished (RFn)",
    "Fin": "Finished (Fin)"
}

FEATURE_LABELS = {
    "Neighborhood": "Neighborhood",
    "GrLivArea": "Living area (sq ft)",
    "LotArea": "Lot area (sq ft)",
    "YearBuilt": "Year built",
    "OverallQual": "Overall quality (1–10)",
    "BedroomAbvGr": "Bedrooms",
    "FullBath": "Full bathrooms",
    "GarageCars": "Garage capacity (cars)",
    "TotalBsmtSF": "Basement area (sq ft; 0 = none)",
    "Fireplaces": "Fireplaces",
    "KitchenQual": "Kitchen quality",
    "ExterQual": "Exterior material quality",
    "HeatingQC": "Heating quality",
    "BsmtQual": "Basement quality",
    "GarageFinish": "Garage interior finish",
    "GarageQual": "Garage quality"
}

# default, minimum, maximum for each property field
NUMERIC_PROPERTY_FIELDS = {
    "GrLivArea": (1500, 1, 100000),       # Above-ground living area (sq ft)
    "LotArea": (8500, 1, 10000000),       # Total lot area (sq ft)
    "YearBuilt": (1990, 1800, 2026),      # Year the house was originally built
    "OverallQual": (6, 1, 10),            # Overall material and finish quality
    "BedroomAbvGr": (3, 0, 20),           # Bedrooms above ground
    "FullBath": (2, 0, 20),               # Full bathrooms above ground
    "GarageCars": (2, 0, 10),             # Garage capacity (number of cars)
    "TotalBsmtSF": (800, 0, 100000),      # Total basement area (sq ft)
    "Fireplaces": (0, 0, 10)              # Number of fireplaces
}

FEATURE_LABELS.update({
    "GrLivArea": "Above-ground living area (sq ft) — GrLivArea",
    "LotArea": "Total lot area (sq ft) — LotArea",
    "YearBuilt": "Year originally built — YearBuilt",
    "OverallQual": "Overall material and finish quality (1–10) — OverallQual",
    "BedroomAbvGr": "Above-ground bedrooms — BedroomAbvGr",
    "FullBath": "Full bathrooms above ground — FullBath",
    "GarageCars": "Garage capacity (number of cars) — GarageCars",
    "TotalBsmtSF": "Total basement area (sq ft) — TotalBsmtSF",
    "Fireplaces": "Number of fireplaces — Fireplaces"
})

RENOVATION_FIELDS = {
    "KitchenQual": "Kitchen quality",
    "ExterQual": "Exterior material quality",
    "HeatingQC": "Heating quality",
    "BsmtQual": "Basement quality",
    "GarageFinish": "Garage interior finish",
    "GarageQual": "Garage quality"
}


def typical_value(X, col):
    series = X[col].dropna()

    if series.empty:
        return np.nan

    if col in X.select_dtypes(include=np.number).columns:
        return float(series.median())

    return str(series.mode().iloc[0])


def member3_calculate_smartroi(model, X, property_values, now_values, after_values,
                               purchase_price, renovation_budget):
    if purchase_price <= 0:
        return {"error": "Purchase price must be greater than zero."}

    if renovation_budget < 0:
        return {"error": "Renovation budget cannot be negative."}

    # exact features expected by Member 2's trained model
    model_columns = list(model.feature_names_in_)

    # confirm all required model columns are present
    missing = [c for c in FEATURE_LABELS if c not in model_columns]
    if missing:
        return {"error": f"These required features are missing from the trained model: {missing}"}

    # start with typical values for features not collected in the form
    original_values = {col: typical_value(X, col) for col in model_columns}

    # apply the user-entered property details
    for col, value in property_values.items():
        original_values[col] = value

    # build original feature row in the exact model column order
    original = pd.DataFrame(
        [[original_values[c] for c in model_columns]],
        columns=model_columns
    )

    # apply the "current condition" values first
    for col, value in now_values.items():
        original.loc[0, col] = value

    # separate copy for the simulated renovation
    renovated = original.copy()

    for col, value in after_values.items():
        renovated.loc[0, col] = value

    try:
        before_price = float(model.predict(original)[0])
        after_price = float(model.predict(renovated)[0])
    except Exception as error:
        return {"error": f"Prediction failed: {error}"}

    total_investment = purchase_price + renovation_budget
    estimated_profit = after_price - total_investment
    roi = estimated_profit / total_investment * 100

    if roi > 0:
        recommendation = "Potentially profitable."
    elif roi < 0:
        recommendation = "Potential loss."
    else:
        recommendation = "Break-even."

    changes = []
    for col in now_values:
        old = now_values[col]
        new = after_values[col]

        if old != new:
            changes.append({
                "Feature": RENOVATION_FIELDS[col],
                "Before": QUALITY_LABELS.get(old, old),
                "After": QUALITY_LABELS.get(new, new)
            })

    return {
        "original_prediction": before_price,
        "renovated_prediction": after_price,
        "purchase_price": purchase_price,
        "renovation_cost": renovation_budget,
        "total_investment": total_investment,
        "estimated_profit": estimated_profit,
        "roi": roi,
        "recommendation": recommendation,
        "changes": changes,
    }
