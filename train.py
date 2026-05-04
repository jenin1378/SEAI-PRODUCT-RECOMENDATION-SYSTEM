import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import numpy as np

print("Loading dataset...")

# Load data
events = pd.read_csv("events.csv")
items1 = pd.read_csv("item_properties_part1.csv")
items2 = pd.read_csv("item_properties_part2.csv")

# -------------------------------
# 🔥 STEP 1: REDUCE DATA SIZE
# -------------------------------

print("Reducing dataset size...")

# Take only first 100k rows
events = events.head(100000)

# Keep top active users
top_users = events['visitorid'].value_counts().head(1000).index
events = events[events['visitorid'].isin(top_users)]

# Keep top popular items
top_items = events['itemid'].value_counts().head(1000).index
events = events[events['itemid'].isin(top_items)]

# -------------------------------
# 🔥 STEP 2: SCORE EVENTS
# -------------------------------

print("Mapping event scores...")

events['score'] = events['event'].map({
    'view': 1,
    'addtocart': 2,
    'transaction': 3
})

# -------------------------------
# 🔥 STEP 3: USER-ITEM MATRIX
# -------------------------------

print("Creating user-item matrix...")

user_item = events.groupby(['visitorid', 'itemid'])['score'].sum().unstack().fillna(0)

# -------------------------------
# 🔥 STEP 4: BEHAVIOR SIMILARITY
# -------------------------------

print("Computing behavior similarity...")

behavior_sim = cosine_similarity(user_item.T)

# -------------------------------
# 🔥 STEP 5: ITEM FEATURES
# -------------------------------

print("Processing item properties...")

items = pd.concat([items1, items2])
items = items.drop_duplicates(subset=["itemid", "property", "value"])

# Keep only category
items = items[items['property'] == 'categoryid']

item_category = items.groupby('itemid')['value'].first()
item_df = pd.DataFrame(item_category)

# Encode category
le = LabelEncoder()
item_df['category'] = le.fit_transform(item_df['value'])

# Keep only items present in user_item
item_df = item_df[item_df.index.isin(user_item.columns)]

# Align order
item_df = item_df.loc[user_item.columns]

# -------------------------------
# 🔥 STEP 6: ITEM SIMILARITY
# -------------------------------

print("Computing item similarity...")

item_sim = cosine_similarity(item_df[['category']])

# -------------------------------
# 🔥 STEP 7: HYBRID MODEL
# -------------------------------

print("Combining models...")

final_sim = 0.7 * behavior_sim + 0.3 * item_sim

# -------------------------------
# 🔥 STEP 8: SAVE MODEL
# -------------------------------

print("Saving model...")

items_list = list(user_item.columns)

pickle.dump(final_sim, open("model.pkl", "wb"))
pickle.dump(items_list, open("items.pkl", "wb"))

print("✅ Hybrid model training completed successfully!")