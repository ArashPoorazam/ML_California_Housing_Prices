import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
import tarfile
import urllib.request

from scipy import stats
from pathlib import Path
from scipy.stats import randint
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline, make_pipeline
from packaging.version import Version
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.feature_selection import SelectFromModel

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV

from CustomTransformations import ClusterSimilarity

assert sys.version_info >= (3, 10)
assert Version(sklearn.__version__) >= Version("1.6.1")


# log and build the best model
def main():
    housing_full = load_housing_data()

    housing_full["income_cat"] = pd.cut(
        housing_full["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )
    
    # we only use one in this codebase anyway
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

    cluster_simil = ClusterSimilarity(n_clusters=44, gamma=1., random_state=42)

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
            ("random_forest", RandomForestRegressor(random_state=42, n_jobs=5, max_features=6)),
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
        n_iter=10, 
        cv=3,
        scoring='neg_root_mean_squared_error', 
        random_state=42,
        n_jobs=1,
    )
    rnd_search.fit(training_data, training_labels)

    # hyperparameters search resaults
    cv_res = pd.DataFrame(rnd_search.cv_results_)
    cv_res.sort_values(by="mean_test_score", ascending=False, inplace=True)
    print(f"\nFull resualt:\n{cv_res.head()}")

    print(f"\ncroess validation prams:\n{rnd_search.best_params_}")

    # Analyzing the Best Models and features
    final_model: Pipeline = rnd_search.best_estimator_ # type: ignore
    feature_importances = final_model["random_forest"].feature_importances_ # type: ignore

    # sort feature importance scores 
    feature_names = final_model.named_steps["preprocessing"].get_feature_names_out()
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": feature_importances
    })
    importance_df = importance_df.sort_values("importance", ascending=False)

    print(f"\nImportant features:\n{importance_df.to_string(index=False)}")

    # select most useful features
    selector = SelectFromModel(
        final_model.named_steps["random_forest"],
        threshold="median",
        prefit=True
    )

    # preprocess training data
    X_train_prepared = final_model.named_steps["preprocessing"].transform(training_data)
    X_train_reduced = selector.transform(X_train_prepared)

    # preprocess test data
    X_test_prepared = final_model.named_steps["preprocessing"].transform(test_data)
    X_test_reduced = selector.transform(X_test_prepared)

    selected_mask = selector.get_support()
    selected_features = feature_names[selected_mask]

    print(f"\nSelected features ({len(selected_features)}):")
    print(selected_features)

    # retrain reduced model
    reduced_model = RandomForestRegressor(
        **final_model.named_steps["random_forest"].get_params()
    )

    reduced_model.fit(X_train_reduced, training_labels)

    # RMSE training set
    train_predictions = reduced_model.predict(X_train_reduced)
    training_rmse = root_mean_squared_error(training_labels, train_predictions)

    # RMSE test set
    test_predictions = reduced_model.predict(X_test_reduced)
    test_rmse = root_mean_squared_error(test_labels, test_predictions)

    # Confidence
    confidence = 0.95

    predictions = final_model.predict(test_data)
    squared_errors = (predictions - test_labels.to_numpy()) ** 2

    boot_result = stats.bootstrap(
        (squared_errors,),
        rmse_from_squared_errors,
        confidence_level=0.95,
        rng=np.random.default_rng(42),
    )

    rmse_lower = boot_result.confidence_interval.low
    rmse_upper = boot_result.confidence_interval.high

    print(f"\ntraining set rmse: {training_rmse}")
    print(f"\nrmse_lower: {rmse_lower}")
    print(f"rmse_upper: {rmse_upper}")
    print(f"test set rmse: {test_rmse}")

    joblib.dump(final_model, "best_model.pkl")



def rmse_from_squared_errors(data, axis):
    return np.sqrt(np.mean(data, axis=axis))
    
def column_ratio(X):
    return X[:, [0]] / X[:, [1]]

def ratio_name(function_transformer, feature_names_in):
    return ["ratio"] # feature names out

def ratio_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(column_ratio, feature_names_out=ratio_name),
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