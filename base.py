import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# load data set
data = load_breast_cancer()


df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

df.head()

print(data.target_names)

print(df.info())
print(df.shape)
print(df.describe())
print(df['target'].value_counts())

print(df.isnull().sum())

X = df.drop('target', axis=1)
y = df['target']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


'''


Why check missing values?

Missing values can:

reduce model accuracy
cause algorithm failures
introduce bias
Why train-test split?

To evaluate performance on unseen data.

Without this:
model may overfit.

Why feature scaling?

Important because features have different ranges.

Examples:

mean radius → larger values
smoothness → small decimals

Without scaling:
distance-based algorithms behave poorly.

Especially important for:

Logistic Regression
SVM
k-NN

'''


models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Support Vector Machine": SVC(),
    "K-Nearest Neighbors": KNeighborsClassifier()
}

results = []

for name, model in models.items():

    # Models needing scaled data
    if name in ["Logistic Regression", "Support Vector Machine", "K-Nearest Neighbors"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    results.append([name, accuracy])

    print(f"\n{name}")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))


results_df = pd.DataFrame(results, columns=["Model", "Accuracy"])
print(results_df)


# plt.figure(figsize=(10,6))
# sns.barplot(x='Model', y='Accuracy', data=results_df)
# plt.xticks(rotation=45)
# plt.title("Classification Model Comparison")
# plt.show()



best = results_df.loc[results_df['Accuracy'].idxmax()]
worst = results_df.loc[results_df['Accuracy'].idxmin()]

print("Best Model:")
print(best)

print("\nWorst Model:")
print(worst)