```python
# pip install pandas scikit-learn
import pandas as pd
# import pandas and use the alias pd below
from sklearn.model_selection import train_test_split
# split data into training and testing sets
from sklearn.preprocessing import OneHotEncoder
# turn categorical features into 0/1 vectors
from sklearn.compose import ColumnTransformer
# apply different preprocessing to different columns: numerical -> median, categorical -> mode + one-hot
from sklearn.pipeline import Pipeline
# chain preprocessing and the model into one pipeline
# Pipeline wraps “clean data → feed model” into a single conveyor belt.
# Later you just call fit once on the pipeline and it runs everything in order;
# when you predict, it automatically cleans new data the same way before feeding the model—no missed steps, no wrong order.
from sklearn.ensemble import RandomForestClassifier
# random-forest classifier, tree-based
# equivalent to judging survival 100 times and taking the majority vote (each tree is an independent judgment)
from sklearn.impute import SimpleImputer
# missing-value imputer

# 1. load data
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

# 2. pick the simplest features
num_cols  = ['Age', 'Fare']
# numerical columns
cat_cols  = ['Sex']
# start with one categorical feature; others can be added later:
# cat_cols = ['Sex', 'Embarked', 'Pclass', 'CabinDeck', 'Title']
# putting Sex + Embarked + Pclass into the model first usually lifts baseline accuracy from ≈0.75 → ≈0.79.
# then try CabinDeck and Title step by step, watching CV (cross-validation) score; roll back if it drops.
# categorical columns

X = train[num_cols + cat_cols]
# training feature matrix; rows are passengers, columns are features
y = train['Survived']
# training labels: 0 = not survived, 1 = survived
X_test = test[num_cols + cat_cols]
# testing feature matrix for later prediction

# 3. preprocessing + model in one go
preprocess = ColumnTransformer([
        ('num',  SimpleImputer(strategy='median'), num_cols),
        # numerical columns use median to fill NaNs; median is robust to outliers
        ('cat',  Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                           # categorical columns use mode (most frequent) to fill NaNs
                           # numerical -> median (robust); categorical -> mode (highest frequency)
                           # numerical columns do not need one-hot because they are already continuous or ordered
                           # categorical columns are discrete and unordered, so must be converted to 0/1 vectors
                           ('ohe', OneHotEncoder(handle_unknown='ignore'))]),
               cat_cols)
    ])
# one-hot encodes Sex into two columns: male and female, each 0/1
model = Pipeline([
        ('prep', preprocess),
        ('clf',  RandomForestClassifier(n_estimators=100, random_state=42))
    ])
# prep is preprocess
# run preprocess for cleaning and encoding, then feed to a 100-tree random forest
# random_state=42 ensures reproducibility (random seed 42)
# 4. train + predict
model.fit(X, y)
# fit the pipeline on training data
pred = model.predict(X_test)
# produce 0/1 predictions on the test set

# 5. save submission file
submit = pd.DataFrame({'PassengerId': test['PassengerId'], 'Survived': pred})
submit.to_csv('submission_titanic.csv', index=False)
print('Titanic baseline done!')
```