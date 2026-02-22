# ML_California_Housing_Prices
Machine learning project for California Housing Prices dataset.<br>
This dataset is based on data from the 1990 California
census and includes metrics such as the population, median income, and median housing price
for each block group in California.<br>

Our goal is to predict the housing prices with other attribute of the dataset.

# Instalation
1. install uv package manager

mac & linux:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```
windows:
```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
2. run the project, it will install dependencies automatically.
```
uv run main.py
```

## Run the model
```
uv run model.py
```
## Plot the data
```
uv run plot.py
```
- Read `reports.md` for more information about the model and the data

- Read `pyproject.toml` to see dependencies

- cache_dir directory is for caching different hyperparameters

- dataset directory is downloaded California Housing Prices dataset

- graphs directory is for generated graphs from `plot.py`
