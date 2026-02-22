import sys
import sklearn
import tarfile
import pandas as pd
import numpy as np
import urllib.request
import matplotlib.pyplot as plt

from pathlib import Path
from pandas.plotting import scatter_matrix
from packaging.version import Version
from sklearn.model_selection import StratifiedShuffleSplit

from CustomTransformations import ClusterSimilarity

assert sys.version_info >= (3, 10)
assert Version(sklearn.__version__) >= Version("1.6.1")


# plot the data
# uncomment line 25 and 26 if you only want to plot the training set
def main():
    housing_full: pd.DataFrame = load_housing_data()

    # splits = stratified_split(housing_full)
    # housing_full = splits[0]

    plot_house_value(housing_full)
    plot_housing_map(housing_full)
    plot_scatter_matrix(housing_full)
    plot_full_histograms(housing_full)
    plot_income_categories(housing_full)
    plot_highly_populated_areas(housing_full)


def plot_full_histograms(data: pd.DataFrame):
    plt.rc('font', size=14)
    plt.rc('axes', labelsize=14, titlesize=14)
    plt.rc('legend', fontsize=14)
    plt.rc('xtick', labelsize=10)
    plt.rc('ytick', labelsize=10)

    data.hist(bins=50, figsize=(12, 8))
    plt.savefig("graphs/full-histograms.png", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_income_categories(data: pd.DataFrame):
    data["income_cat"] = pd.cut(
        data["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    cat_counts = data["income_cat"].value_counts().sort_index()
    cat_counts.plot.bar(rot=0, grid=True)
    plt.xlabel("Income category")
    plt.ylabel("Number of districts")
    plt.savefig("graphs/income-categories.png", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_housing_map(data: pd.DataFrame):
    data.plot(
        kind="scatter", 
        x="longitude", 
        y="latitude", 
        grid=True,
        s=data["population"] / 100, 
        label="population",
        c="median_house_value", 
        cmap="jet", 
        colorbar=True,
        legend=True, 
        sharex=False, 
        figsize=(10, 7)
    )
    
    plt.savefig("graphs/housing-map.png", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_house_value(data: pd.DataFrame):
    # choose median income because it has most correlation
    data.plot(kind="scatter", x="median_income", y="median_house_value", alpha=0.1, grid=True)

    plt.savefig("graphs/house-value.png")
    plt.clf()


def plot_scatter_matrix(data: pd.DataFrame):
    attributes = ["median_house_value", "median_income", "total_rooms", "housing_median_age"]
    scatter_matrix(data[attributes], figsize=(12, 8))

    plt.savefig("graphs/scatter-matrix.png", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_highly_populated_areas(data: pd.DataFrame):
    cluster_simil = ClusterSimilarity(n_clusters=10, gamma=1., random_state=42)
    similarities = cluster_simil.fit_transform(data[["latitude", "longitude"]])

    housing_renamed = data.rename(columns={
        "latitude": "Latitude", 
        "longitude": "Longitude",
        "population": "Population",
        "median_house_value": "Median house value (USD)"}
    )
    housing_renamed["Max cluster similarity"] = similarities.max(axis=1)

    housing_renamed.plot(
        kind="scatter", 
        x="Longitude", 
        y="Latitude", 
        grid=True,              
        s=housing_renamed["Population"] / 100, 
        label="Population",
        c="Max cluster similarity",
        cmap="jet", 
        colorbar=True,
        legend=True,
        sharex=False, 
        figsize=(10, 7)
    )
    
    # plot the k-mean clustering
    plt.plot(
        cluster_simil.kmeans_.cluster_centers_[:, 1],
        cluster_simil.kmeans_.cluster_centers_[:, 0],
        linestyle="",
        color="black", 
        marker="X", 
        markersize=10,
        label="Cluster centers"
    )
    plt.legend(loc="upper right")  

    plt.savefig("graphs/highly-populated-areas.png", dpi=300, bbox_inches="tight")
    plt.clf()


def stratified_split(
        data: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

    data = data.copy()

    data["income_cat"] = pd.cut(
        data["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_index, test_index = next(
        splitter.split(data, data["income_cat"])
    )

    strat_train_set = data.iloc[train_index].drop(columns=["income_cat"])
    strat_test_set = data.iloc[test_index].drop(columns=["income_cat"])

    return strat_train_set, strat_test_set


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