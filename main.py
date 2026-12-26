import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

df = pd.read_csv("KNNAlgorithmDataset.csv")
X = df[[ 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
       'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
       'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
       'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
       'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se',
       'fractal_dimension_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave points_worst',
       'symmetry_worst']].values


Y = df['fractal_dimension_worst'].values
#normalizing
X = preprocessing.StandardScaler().fit(X).transform(X.astype(float))

#train_test split
X_train , X_test , Y_train , Y_test = train_test_split(X , Y , test_size=0.2 , random_state=4)

#training our model
k = 5
neigh = KNeighborsClassifier(n_neighbors=k).fit(X_train , Y_train)
yhat = neigh.predict(X_test)


#KNN evaluation
print("Train set Accuracy :" , metrics.accuracy_score(Y_train , neigh.predict(X_train)))
print("Test set Accuracy :" , metrics.accuracy_score(Y_test , yhat))


