import pandas as pd
df = pd.read_csv("data/processed/demand_features.csv")
print(df.shape)
print(df.isnull().sum())