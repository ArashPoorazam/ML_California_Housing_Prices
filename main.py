import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
import tarfile
import urllib.request
import matplotlib.pyplot as plt

from scipy import stats
from pathlib import Path
from scipy.stats import randint
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.compose import ColumnTransformer, make_column_selector, make_column_transformer
from sklearn.pipeline import Pipeline, make_pipeline
from packaging.version import Version
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics.pairwise import rbf_kernel

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV

from CustomTransformations import ClusterSimilarity

assert sys.version_info >= (3, 10)
assert Version(sklearn.__version__) >= Version("1.6.1")


# confidence
def main():
    housing_full = load_housing_data()

    housing_full["income_cat"] = pd.cut(
        housing_full["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )
    
    splitter = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=42)
    strat_splits = []
    for train_index, test_index in splitter.split(housing_full, housing_full["income_cat"]):
        strat_train_set_n = housing_full.iloc[train_index]
        strat_test_set_n = housing_full.iloc[test_index]
        strat_splits.append([strat_train_set_n, strat_test_set_n])

    print(f"\ncategories: {len(strat_splits)}")

    # get the different splits
    strat_train_set_0, strat_test_set_0 = strat_splits[0]

    # drop income_cat column
    for train_set, test_set in strat_splits:
        for set_ in (train_set, test_set):
            set_.drop("income_cat", axis=1, inplace=True)

    # original copy of training/testing data
    training_data : pd.DataFrame = strat_train_set_0.drop("median_house_value", axis=1)
    training_labels : pd.DataFrame = strat_train_set_0["median_house_value"].copy()

    test_data : pd.DataFrame = strat_test_set_0.drop("median_house_value", axis=1)
    test_labels : pd.DataFrame = strat_test_set_0["median_house_value"].copy()

    # pipeline
    cat_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    log_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log, feature_names_out="one-to-one"),
        StandardScaler()
    )

    cluster_simil = ClusterSimilarity(n_clusters=45, gamma=1., random_state=42)

    default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocessing = ColumnTransformer(
        [
            ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
            ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
            ("people_per_house", ratio_pipeline(), ["population", "households"]),
            ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
            ("geo", cluster_simil, ["latitude", "longitude"]),
            ("cat", cat_pipeline, make_column_selector(dtype_include=np.dtype(object))),
        ],
        remainder=default_num_pipeline # one column remaining: housing_median_age
    ) 

    # make random forest pipeline
    full_pipeline = Pipeline(
        [
            ("preprocessing", preprocessing),
            ("random_forest", RandomForestRegressor(random_state=42, n_jobs=5, max_features=9)),
        ], 
        memory="cache_dir"   # <-- caching enabled | ( rm -rf cache_dir ) <-- for removing cache
    )

    # Randomize Search
    param_distribs = {
        'preprocessing__geo__n_clusters': randint(low=40, high=50),
        'random_forest__max_features': randint(low=5, high=10),
    }

    rnd_search = RandomizedSearchCV(
        full_pipeline, 
        param_distributions=param_distribs, 
        n_iter=20, 
        cv=3,
        scoring='neg_root_mean_squared_error', 
        random_state=42,
        n_jobs=1,
    )
    rnd_search.fit(training_data, training_labels)

    # test
    predictions = rnd_search.predict(test_data)
    test_rmse  = root_mean_squared_error(test_labels, predictions)
    print(test_rmse)

    # resaults
    cv_res = pd.DataFrame(rnd_search.cv_results_)
    cv_res.sort_values(by="mean_test_score", ascending=False, inplace=True)
    print(f"\nFull resualt:\n{cv_res.head()}")

    print(f"\ncroess validation des:\n{rnd_search.best_params_}")

    # Analyzing the Best Models and Their Errors
    final_model: Pipeline = rnd_search.best_estimator_ # type: ignore
    feature_importances = final_model["random_forest"].feature_importances_ # type: ignore
    print(f"\nfeature importance:\n{feature_importances.round(2)}")

    # sort these importance scores in descending order and display them next to their
    # corresponding attribute names:
    feature_names = final_model.named_steps["preprocessing"].get_feature_names_out()
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": feature_importances
    })

    importance_df = importance_df.sort_values("importance", ascending=False)

    print(f"\nImportant features:\n{importance_df.to_string(index=False)}")

    # Confidence
    confidence = 0.95

    predictions = final_model.predict(test_data) 
    squared_errors = (predictions - test_labels) ** 2

    boot_result = stats.bootstrap(
        [squared_errors], 
        rmse,
        confidence_level=confidence, 
        rng=np.random.default_rng(42)
    )
    rmse_lower, rmse_upper = boot_result.confidence_interval
    print(f"\nrmse_lower: {rmse_lower}")
    print(f"\nrmse_upper: {rmse_upper}")

    joblib.dump(final_model, "my_california_housing_model.pkl")
    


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