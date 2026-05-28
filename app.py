# `app.py` — AdaBoost Regressor with Hyperparameter Tuning
"""
Streamlit App — AdaBoost Regressor on Salary Dataset
With Hyperparameter Tuning using GridSearchCV

Run:
streamlit run app.py
"""

# ── Import Libraries ─────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    KFold
)

from sklearn.ensemble import AdaBoostRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="AdaBoost Salary Predictor",
    page_icon="💰",
    layout="wide"
)

st.title("💰 AdaBoost Regressor — Salary Prediction")

st.write(
    "Predict Salary using AdaBoost Regression "
    "with Hyperparameter Tuning."
)

# ── Load Dataset ─────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("Salary.csv")

df = load_data()

# ── Dataset Preview ──────────────────────────────────────
st.subheader("Dataset Preview")

c1, c2, c3 = st.columns(3)

c1.metric("Rows", df.shape[0])

c2.metric("Columns", df.shape[1])

c3.metric(
    "Missing Values",
    int(df.isnull().sum().sum())
)

st.dataframe(df, use_container_width=True)

# ── Statistics ───────────────────────────────────────────
st.subheader("Statistics")

st.dataframe(
    df.describe().round(2),
    use_container_width=True
)

# ── Sidebar ──────────────────────────────────────────────
st.sidebar.header("Hyperparameter Grid")

n_estimators = st.sidebar.multiselect(
    "n_estimators",
    [50, 100, 200],
    default=[50, 100]
)

learning_rate = st.sidebar.multiselect(
    "learning_rate",
    [0.01, 0.1, 0.5, 1.0],
    default=[0.1, 1.0]
)

loss = st.sidebar.multiselect(
    "loss",
    ["linear", "square", "exponential"],
    default=["linear", "square"]
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2,
    0.05
)

run = st.sidebar.button("🚀 Train Model")

# ── Train Model ──────────────────────────────────────────
if run:

    x = df.drop(columns=["Salary"])

    y = df["Salary"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=42
    )

    # ── Hyperparameter Grid ───────────────────────────
    param_grid = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "loss": loss
    }

    # ── GridSearchCV ─────────────────────────────────
    with st.spinner("Running Hyperparameter Tuning..."):

        grid = GridSearchCV(
            estimator=AdaBoostRegressor(
                random_state=42
            ),

            param_grid=param_grid,

            scoring="r2",

            cv=KFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            ),

            n_jobs=-1
        )

        grid.fit(x_train, y_train)

    # ── Best Model ───────────────────────────────────
    m = grid.best_estimator_

    # ── Predictions ──────────────────────────────────
    y_pred = m.predict(x_test)

    # ── Metrics ──────────────────────────────────────
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    # ── Results ──────────────────────────────────────
    st.subheader("Results")

    r1, r2c, r3, r4, r5 = st.columns(5)

    r1.metric("R² Score", f"{r2:.4f}")

    r2c.metric("MAE", f"${mae:,.0f}")

    r3.metric("RMSE", f"${rmse:,.0f}")

    r4.metric(
        "Best CV Score",
        f"{grid.best_score_:.4f}"
    )

    r5.metric(
        "Combinations Tried",
        len(grid.cv_results_["params"])
    )

    # ── Best Hyperparameters ─────────────────────────
    st.subheader("Best Hyperparameters")

    st.json(grid.best_params_)

    # ── Actual vs Predicted ──────────────────────────
    st.subheader("Actual vs Predicted Salary")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.8,
        s=80
    )

    lims = [
        min(y_test.min(), y_pred.min()) - 5000,
        max(y_test.max(), y_pred.max()) + 5000
    ]

    ax.plot(
        lims,
        lims,
        "r--",
        linewidth=1.5,
        label="Perfect Prediction"
    )

    ax.set_xlabel("Actual Salary")

    ax.set_ylabel("Predicted Salary")

    ax.legend()

    st.pyplot(fig)

    plt.close()

    # ── Residual Plot ────────────────────────────────
    st.subheader("Residuals Plot")

    residuals = y_test.values - y_pred

    fig, ax = plt.subplots(figsize=(6, 3))

    ax.scatter(
        y_pred,
        residuals,
        alpha=0.8,
        s=80
    )

    ax.axhline(
        0,
        linestyle="--",
        color="red"
    )

    ax.set_xlabel("Predicted Salary")

    ax.set_ylabel("Residuals")

    st.pyplot(fig)

    plt.close()

    # ── Prediction Table ─────────────────────────────
    st.subheader("Test Set Predictions")

    results_df = x_test.copy()

    results_df["Actual Salary"] = y_test.values

    results_df["Predicted Salary"] = y_pred.round(0)

    results_df["Error"] = (
        y_test.values - y_pred
    ).round(0)

    st.dataframe(
        results_df.reset_index(drop=True),
        use_container_width=True
    )

    # ── Predict Custom Input ─────────────────────────
    st.subheader("🔮 Predict Salary")

    years = st.number_input(
        "Years of Experience",
        0.0,
        20.0,
        5.0,
        0.5
    )

    if st.button("Predict Salary"):

        pred = m.predict(
            pd.DataFrame(
                [[years]],
                columns=x.columns
            )
        )[0]

        st.success(
            f"Predicted Salary: ${pred:,.0f}"
        )

else:

    st.info(
        "👈 Select hyperparameters "
        "and click Train Model."
    )

