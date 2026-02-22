import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
import tarfile
import urllib.request

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from packaging.version import Version
from sklearn.preprocessing import StandardScaler, FunctionTransformer

assert sys.version_info >= (3, 10)
assert Version(sklearn.__version__) >= Version("1.6.1")


def main():
    final_model_reloaded = joblib.load("best_model.pkl")
    new_data = load_housing_data() # load "new" data

    predictions = final_model_reloaded.predict(new_data)
    
    print("\nPredictions:")
    print("="*100)
    i = 1
    for predict in predictions[:5]:
        print(f"House Value {i}: {predict}")
        i += 1
    print("="*100)


def rmse(squared_errors):
    return np.sqrt(np.mean(squared_errors))
    
def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"] # feature names out

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, 
        feature_names_out=ratio_name),
        StandardScaler(),
    )   

def load_housing_data():
    tarball_path = Path("datasets/housing.tgz")

    if not tarball_path.is_file():
        Path("datasets").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path="datasets", filter="data")
    return pd.read_csv(Path("datasets/housing/housing.csv"))


if __name__ == "__main__":
    main()