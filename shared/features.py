"""


feature sets:
    "raw"                  7 measurements + sex (3 one-hot columns)
    "engineered"           raw + new features found in the EDA
    "transfer_raw"         only Length, Diameter, Whole weight (the Korean data has only these)
    "transfer_engineered"  transfer_raw + new features computed from those three
"""
import numpy as np
import pandas as pd

MEASUREMENTS = ["Length", "Diameter", "Height", "Whole weight",
                "Whole weight.1", "Whole weight.2", "Shell weight"]
TRANSFER = ["Length", "Diameter", "Whole weight"]


def make_features(df, feature_set):
    X = pd.DataFrame(index=df.index)


    if feature_set == "raw" or feature_set == "engineered":
        for col in MEASUREMENTS:
            X[col] = df[col]
        # one-hot encoding of sex
        X["Sex_F"] = (df["Sex"] == "F").astype(int)
        X["Sex_I"] = (df["Sex"] == "I").astype(int)
        X["Sex_M"] = (df["Sex"] == "M").astype(int)

    elif feature_set == "transfer_raw" or feature_set == "transfer_engineered":
        for col in TRANSFER:
            X[col] = df[col]

    else:
        raise ValueError("Unknown feature set: " + feature_set)

    #new features 
    if feature_set == "engineered":
        X["Length / Shell weight"] = df["Length"] / df["Shell weight"]
        X["Whole weight.1 / Shell weight"] = df["Whole weight.1"] / df["Shell weight"]
        X["Shell weight / Whole weight"] = df["Shell weight"] / df["Whole weight"]
        X["Shell weight + Height"] = df["Shell weight"] + df["Height"]

    if feature_set == "engineered" or feature_set == "transfer_engineered":
        X["log(Whole weight)"] = np.log(df["Whole weight"])
        X["Diameter / Length"] = df["Diameter"] / df["Length"]
        X["Whole weight / Length^3"] = df["Whole weight"] / df["Length"] ** 3

    return X