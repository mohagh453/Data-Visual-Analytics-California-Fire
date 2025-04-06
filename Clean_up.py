import pandas as pd
import numpy as np

def Data_load(binary_only=False):
    # Load data and initial cleanup
    data = pd.read_csv("Data/CA_Wildfire_Data.csv", low_memory=False)
    df = data.copy()

    # Remove columns with excessive missing/unknown values
    THRESHOLD = 50000
    cols_to_remove = []
    for col in df.columns:
        null_count = df[col].isnull().sum()
        unknown_count = (df[col] == 'Unknown').sum()

        if null_count + unknown_count > THRESHOLD:
            cols_to_remove.append(col)

    df = df.drop(columns=cols_to_remove)

    # Remove unnecessary columns
    cols_to_drop = [
        '_id', 'OBJECTID', 'Incident Start Date', '* Street Type (e.g. road, drive, lane, etc.)',
        '* Street Name', '* City', 'State', '* CAL FIRE Unit', 'County', 'Community',
        '* Incident Name', 'Incident Number (e.g. CAAEU 123456)', 'x', 'y', 'GLOBALID',
        'Site Address (parcel)'
    ]
    df = df.drop(columns=cols_to_drop)

    # Filter fire-related incidents
    df = df[df["Hazard Type"] == "Fire"]

    # Handle missing values
    df = df.dropna(subset=["* Damage", "* Street Number"])
    df = df[df["* Damage"] != "Inaccessible"]
    
    # Filter for binary classification if requested
    if binary_only:
        df = df[(df["* Damage"] == "No Damage") | (df["* Damage"] == "Destroyed (>50%)")]

    # Filter rows with too many missing values
    df["null_count"] = df.isnull().sum(axis=1)
    df = df[df["null_count"] < 4]

    # Clean year built information
    df['Year Built (parcel)'] = (
        df['Year Built (parcel)']
        .replace([0, 'Unknown', '<NA>', np.nan], np.nan)
        .where(df['Year Built (parcel)'] >= 1000, np.nan)
    )

    # Group-based imputation for year built
    has_year = df.groupby('* Street Number')['Year Built (parcel)'].transform(lambda x: x.notna().any())
    df = df[has_year]
    df['Year Built (parcel)'] = (
        df.groupby('* Street Number')['Year Built (parcel)']
        .transform(lambda x: x.fillna(x.dropna().mode()[0] if not x.dropna().empty else np.nan))
    )

    # Group-based imputation for assessed value
    has_value = df.groupby('* Street Number')['Assessed Improved Value (parcel)'].transform(lambda x: x.notna().any())
    df = df[has_value]
    df['Assessed Improved Value (parcel)'] = (
        df.groupby('* Street Number')['Assessed Improved Value (parcel)']
        .transform(lambda x: x.fillna(x.dropna().mean()))
    )

    # Final cleaning steps
    df['* Fence Attached to Structure'] = df['* Fence Attached to Structure'].fillna('Unknown')
    df = df.drop(columns=["null_count", "* Street Number","Hazard Type", "APN (parcel)"])
    df = df.dropna(subset=["* Roof Construction", "* Eaves", "* Vent Screen",
                           "* Exterior Siding", "* Window Pane"])

    # Convert numeric columns
    df['Year Built (parcel)'] = df['Year Built (parcel)'].astype(int)
    df['Assessed Improved Value (parcel)'] = df['Assessed Improved Value (parcel)'].astype(int)

    df_label = df.iloc[:, 0].to_frame()
    df_feature = df.iloc[:,1:]
    print(df_label['* Damage'].unique())
    damage_mapping = {
        "No Damage": 0,
        "Affected (1-9%)": 1,
        "Minor (10-25%)": 2,
        "Major (26-50%)": 3,
        "Destroyed (>50%)": 4
    }

    # Replace categorical playtime with numeric values
    df_label['* Damage'] = df_label['* Damage'].map(damage_mapping)
    # Automatically detect categorical columns (assuming they are of type 'object')
    categorical_columns_feature = df_feature.select_dtypes(include=['object']).columns
    # Apply one-hot encoding to all categorical columns
    df_encoded_feature = pd.get_dummies(df_feature, columns=categorical_columns_feature, drop_first=True)
    # Assume 'Latitude' and 'Longitude' are the columns you want to leave as is.
    cols_to_convert = df_encoded_feature.columns.difference(['Latitude', 'Longitude'])
    # Convert only those columns to int
    df_encoded_feature[cols_to_convert] = df_encoded_feature[cols_to_convert].astype(int)
    df_encoded_label= df_label.astype(float)
    return df_encoded_label, df_encoded_feature