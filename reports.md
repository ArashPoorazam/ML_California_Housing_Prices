# Reports
This file is the brief observation of my work

## Data Features and correlations
1. The **median_income** is the number one predictor of housing prices

2. **"ocean_proximity_INLAND"** is a category of **"proximity_INLAND"** with the highest correlation of 0.073741 with **"median_house_value"** and the rest of the categories are not really important

3. **"total_bedrooms" / "total_rooms"** and **"total_rooms" / "households"** and **"population" / "households"** have better correlations than their independent attributes

## What we did
1. Split our data base on the strats of **median_income** into 2 training and testing sets in 10 different shuffled way but we onlt used one of them at the end.

2. Copy of training/testing data.

3. Build our pipeline of
    - Created 3 new ratio features with better correlations (**"bedrooms", "rooms_per_house", "people_per_house"**)
    - Log our nominal features (**"total_bedrooms", "total_rooms", "population", "households", "median_income"**) and replace any null indices with median of that feature
    - Created new cluster features **"geo"** with n_cluster to find most populated area of los angles
    - Encode our category feature with OneHotEncoder and replace any null indices with most frequent category in the feature 

4. Choose RandomForestRegressor as best model for this dataset.

5. Used RandomizedSearchCV to find best hyperparameters in our model ('preprocessing__geo__n_clusters', 'random_forest__max_features') with 10 iterations and 3 folds.

6. Analyz and choose the best features for our model and retrained it with our best features

7. Printed as much information as possible

8. Took a final test with our model and printed final RMSE

## Whats did not work
1. Linear Regression was a weak model with 70000 RMSE
2. Decision Tree Regressor resalted in 0.0 RMSE

## Problems
1. Model's RMSE on test set is 42345 and RMSE on training set is 15597, so we have overfit problem

2. Codebase is not scalable