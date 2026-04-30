import pandas as pd
from sklearn.neighbors import NearestNeighbors
import numpy as np
import joblib


df = pd.read_csv("ev_stations_csv.csv")


df = df.dropna(subset=["latitude","longitude"])


coords = np.radians(df[['latitude','longitude']].values)


knn = NearestNeighbors(n_neighbors=5, metric='haversine')
knn.fit(coords)

joblib.dump(df, "ev_data.pkl")
joblib.dump(knn, "knn_model.pkl")

print("DONE: ev_data.pkl + knn_model.pkl created successfully")
