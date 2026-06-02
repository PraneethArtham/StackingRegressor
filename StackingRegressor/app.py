import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import StackingRegressor

from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------------
# CREATE FOLDER
# -----------------------------------

os.makedirs("models", exist_ok=True)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("House Price Prediction")
st.subheader("Stacking Regressor")

# -----------------------------------
# LOAD DATASET
# -----------------------------------

housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

st.write(df.head())

# -----------------------------------
# FEATURES & TARGET
# -----------------------------------

X = df.drop("Price", axis=1)

y = df["Price"]

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# SCALING
# -----------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# -----------------------------------
# BASE MODELS
# -----------------------------------

base_models = [

    ("lr",
     LinearRegression()),

    ("dt",
     DecisionTreeRegressor(
         max_depth=5
     )),

    ("rf",
     RandomForestRegressor(
         n_estimators=100,
         random_state=42
     ))
]

# -----------------------------------
# META MODEL
# -----------------------------------

meta_model = LinearRegression()

# -----------------------------------
# STACKING REGRESSOR
# -----------------------------------

model = StackingRegressor(
    estimators=base_models,
    final_estimator=meta_model
)

model.fit(X_train, y_train)

# -----------------------------------
# SAVE MODEL
# -----------------------------------

pickle.dump(
    model,
    open(
        "models/stacking_regressor.pkl",
        "wb"
    )
)

# -----------------------------------
# EVALUATION
# -----------------------------------

predictions = model.predict(X_test)

mse = mean_squared_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

st.write(f"Mean Squared Error : {mse:.2f}")

st.write(f"R² Score : {r2:.2f}")

# -----------------------------------
# USER INPUT
# -----------------------------------

st.subheader("Enter House Details")

MedInc = st.number_input(
    "Median Income",
    value=3.0
)

HouseAge = st.number_input(
    "House Age",
    value=20.0
)

AveRooms = st.number_input(
    "Average Rooms",
    value=5.0
)

AveBedrms = st.number_input(
    "Average Bedrooms",
    value=1.0
)

Population = st.number_input(
    "Population",
    value=1000.0
)

AveOccup = st.number_input(
    "Average Occupancy",
    value=3.0
)

Latitude = st.number_input(
    "Latitude",
    value=34.0
)

Longitude = st.number_input(
    "Longitude",
    value=-118.0
)

# -----------------------------------
# PREDICTION
# -----------------------------------

if st.button("Predict Price"):

    input_data = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Price : {prediction[0]:.2f}"
    )