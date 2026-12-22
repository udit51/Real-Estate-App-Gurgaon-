
import json
import streamlit as st
import pickle
import pandas as pd
import numpy as np

st.set_page_config(page_title="Viz Demo")



@st.cache_data
def load_data():
    with open('df.pkl', 'rb') as file:
        return pickle.load(file)


@st.cache_resource
def load_portable_model():
    """Load the pre-exported NumPy/JSON model artifacts for cross-version/OS compatibility."""
    with open('model_meta.json', 'r', encoding='utf-8') as f:
        meta = json.load(f)
    arrays = np.load('model_portable.npz')
    ordinal_maps = [
        {val: float(idx) for idx, val in enumerate(cats)}
        for cats in meta['ordinal_categories']
    ]
    ohe_maps = []
    for cats, drop_i in zip(meta['ohe_categories'], meta['ohe_drop_idx']):
        kept = [c for idx, c in enumerate(cats) if idx != drop_i]
        ohe_maps.append((len(kept), {val: idx for idx, val in enumerate(kept)}))
    return {
        'num_cols': meta['num_cols'],
        'cat_cols': meta['cat_cols'],
        'ohe_cols': meta['ohe_cols'],
        'ordinal_maps': ordinal_maps,
        'ohe_maps': ohe_maps,
        'scaler_mean': arrays['scaler_mean'],
        'scaler_scale': arrays['scaler_scale'],
        'children_left': arrays['children_left'],
        'children_right': arrays['children_right'],
        'feature': arrays['feature'],
        'threshold': arrays['threshold'],
        'value': arrays['value'],
        'tree_offsets': arrays['tree_offsets'],
    }


def predict_portable(one_df, model):
    """Run ColumnTransformer + RandomForestRegressor inference in pure NumPy."""
    x_num = (
        one_df[model['num_cols']].to_numpy(dtype=np.float64) - model['scaler_mean']
    ) / model['scaler_scale']
    x_cat = np.column_stack([
        [lookup[v] for v in one_df[col].tolist()]
        for col, lookup in zip(model['cat_cols'], model['ordinal_maps'])
    ]).astype(np.float64)
    ohe_parts = []
    for col, (width, lookup) in zip(model['ohe_cols'], model['ohe_maps']):
        arr = np.zeros((len(one_df), width), dtype=np.float64)
        for r_idx, v in enumerate(one_df[col].tolist()):
            if v in lookup:
                arr[r_idx, lookup[v]] = 1.0
        ohe_parts.append(arr)

    X = np.hstack([x_num, x_cat] + ohe_parts).astype(np.float32)
    lefts = model['children_left']
    rights = model['children_right']
    feats = model['feature']
    threshs = model['threshold']
    vals = model['value']
    offsets = model['tree_offsets']
    n_trees = len(offsets) - 1

    preds = np.empty(len(X), dtype=np.float64)
    for r in range(len(X)):
        row = X[r]
        total = 0.0
        for t in range(n_trees):
            off = int(offsets[t])
            node = 0
            while lefts[off + node] != -1:
                if float(row[feats[off + node]]) <= threshs[off + node]:
                    node = int(lefts[off + node])
                else:
                    node = int(rights[off + node])
            total += vals[off + node]
        preds[r] = total / n_trees
    return preds


@st.cache_data
def load_bot_data():
    return pd.read_csv('dataset/data_viz1.csv')


df = load_data()
portable_model = load_portable_model()


st.header('Enter your inputs')

# property_type
property_type = st.selectbox('Property Type',['flat','house'])

# sector
sector = st.selectbox('Sector',sorted(df['sector'].unique().tolist()))

bedrooms = float(st.selectbox('Number of Bedroom',sorted(df['bedRoom'].unique().tolist())))

bathroom = float(st.selectbox('Number of Bathrooms',sorted(df['bathroom'].unique().tolist())))

balcony = st.selectbox('Balconies',sorted(df['balcony'].unique().tolist()))

property_age = st.selectbox('Property Age',sorted(df['agePossession'].unique().tolist()))

built_up_area = float(st.number_input('Built Up Area'))

servant_room = float(st.selectbox('Servant Room',[0.0, 1.0]))
store_room = float(st.selectbox('Store Room',[0.0, 1.0]))

furnishing_type = st.selectbox('Furnishing Type',sorted(df['furnishing_type'].unique().tolist()))
luxury_category = st.selectbox('Luxury Category',sorted(df['luxury_category'].unique().tolist()))
floor_category = st.selectbox('Floor Category',sorted(df['floor_category'].unique().tolist()))

if st.button('Predict'):

    # form a dataframe
    data = [[property_type, sector, bedrooms, bathroom, balcony, property_age, built_up_area, servant_room, store_room, furnishing_type, luxury_category, floor_category]]
    columns = ['property_type', 'sector', 'bedRoom', 'bathroom', 'balcony',
               'agePossession', 'built_up_area', 'servant room', 'store room',
               'furnishing_type', 'luxury_category', 'floor_category']

    # Convert to DataFrame
    one_df = pd.DataFrame(data, columns=columns)

    # predict
    base_price = float(np.expm1(predict_portable(one_df, portable_model))[0])
    low = max(0.0, base_price - 0.22)
    high = base_price + 0.22

    # display
    st.success(f"The estimated price of the {property_type} is between ₹{round(low, 2)} Cr and ₹{round(high, 2)} Cr")
    st.dataframe(one_df)






####### FOR CHATBOT
from chatbot import property_chatbot
# Use the CSV you just uploaded for the bot's knowledge
bot_df = load_bot_data()
property_chatbot(bot_df)