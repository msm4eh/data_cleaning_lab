# %% 
# Step Four: creating the functions for college data set

def load_college_data(path):
    return pd.read_csv(path)

def fill_missing_values(df):
    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    return df


def create_target(df):
    df["grad_ontime_above_median"] = (
        df["grad_100_percentile"] > 50
    ).astype(int)

    print("Prevalence:")
    print(df["grad_ontime_above_median"].value_counts(normalize=True))
    return df

def drop_unneeded_columns(df):
    drop = [
        "index", "unitid", "chronname", "city", "site",
        "hbcu", "flagship", "nicknames", "similar", "state",
        "counted_pct", "long_x", "lat_y", "vsa_year",
        "vsa_grad_after4_first", "vsa_grad_elsewhere_after4_first",
        "vsa_enroll_after4_first", "vsa_enroll_elsewhere_after4_first",
        "vsa_grad_after6_first", "vsa_grad_elsewhere_after6_first",
        "vsa_enroll_after6_first", "vsa_enroll_elsewhere_after6_first",
        "vsa_grad_after4_transfer", "vsa_grad_elsewhere_after4_transfer",
        "vsa_enroll_after4_transfer", "vsa_enroll_elsewhere_after4_transfer",
        "vsa_grad_after6_transfer", "vsa_grad_elsewhere_after6_transfer",
        "vsa_enroll_after6_transfer", "vsa_enroll_elsewhere_after6_transfer"
    ]

    return df.drop(columns=[c for c in drop if c in df.columns])

def collapse_factor_levels(df):
    top_carnegie = df["carnegie_ct"].value_counts().nlargest(5).index

    df["carnegie_ct"] = df["carnegie_ct"].apply(
        lambda x: x if x in top_carnegie else "Other"
    ).astype("category")

    return df


def scale_numeric(df):
    num_cols = list(df.select_dtypes("number"))
    num_cols.remove("grad_ontime_above_median")

    df[num_cols] = MinMaxScaler().fit_transform(df[num_cols])
    return df

def encode_categoricals(df):
    cat_cols = list(df.select_dtypes("category"))
    return pd.get_dummies(df, columns=cat_cols)

def split_data(df):
    train, test = train_test_split(
        df,
        train_size=0.7,
        stratify=df.grad_ontime_above_median,
        random_state=42
    )

    tune, test = train_test_split(
        test,
        train_size=0.5,
        stratify=test.grad_ontime_above_median,
        random_state=42
    )

    return train, tune, test



#%% Part Four: Creating functions for job data set

def load_job_data(path):
    return pd.read_csv(path)

def fill_missing_values(df):
    num_cols_job = df.select_dtypes("number").columns
    df[num_cols_job] = df[num_cols_job].fillna(df[num_cols_job].median())

    cat_cols_job = df.select_dtypes(include=["object", "category"]).columns
    df[cat_cols_job] = df[cat_cols_job].fillna("Unknown")

    return df

def create_target(df):
    df["placed"] = (df["status"] == "Placed").astype(int)

    print("Prevalence:")
    print(df["placed"].value_counts(normalize=True))

    return df

def drop_unneeded_columns(df):
    drop_job = ["sl_no", "salary", "status"]
    return df.drop(columns=[c for c in drop_job if c in df.columns])

def collapse_factor_levels(df):
    df["specialisation"] = df["specialisation"].apply(
        lambda x: x if x in ["Mkt&HR", "Mkt&Fin"] else "Other"
    ).astype("category")

    return df

def scale_numeric(df):
    num_cols_job = list(df.select_dtypes("number"))
    num_cols_job.remove("placed")

    df[num_cols_job] = MinMaxScaler().fit_transform(df[num_cols_job])
    return df

def encode_categoricals(df):
    cat_cols_job = list(df.select_dtypes("category"))
    return pd.get_dummies(df, columns=cat_cols_job)

def split_data(df):
    train_job, test_job = train_test_split(
        df,
        train_size=0.7,
        stratify=df.placed,
        random_state=42
    )

    tune_job, test_job = train_test_split(
        test_job,
        train_size=0.5,
        stratify=test.placed,
        random_state=42
    )

    return train_job, tune_job, test_job