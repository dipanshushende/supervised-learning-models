import io
import base64
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template_string, request
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

app = Flask(__name__)

# 1. Load & Preprocess Housing.csv
df_house = pd.read_csv("Housing.csv")
X_house = df_house.drop(columns=["price"])
y_house = df_house["price"]

num_cols = X_house.select_dtypes(include=["number"]).columns
cat_cols = X_house.select_dtypes(exclude=["number"]).columns

if len(num_cols) > 0:
    X_house[num_cols] = SimpleImputer(strategy="median").fit_transform(X_house[num_cols])
if len(cat_cols) > 0:
    X_house[cat_cols] = X_house[cat_cols].fillna("Missing")
    X_house = pd.get_dummies(X_house, columns=cat_cols, drop_first=True)

house_feature_cols = X_house.columns.tolist()

# 2. Train-Test Split & Model Training
Xh_train, Xh_test, yh_train, yh_test = train_test_split(
    X_house, y_house, test_size=0.2, random_state=42
)

house_model = LinearRegression()
house_model.fit(Xh_train, yh_train)
yh_pred = house_model.predict(Xh_test)

house_mse = mean_squared_error(yh_test, yh_pred)
house_r2 = r2_score(yh_test, yh_pred)

# 3. Generate Actual vs Predicted Plot
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(yh_test, yh_pred, alpha=0.65, color="#2563eb", edgecolors="k")
ax.plot([yh_test.min(), yh_test.max()], [yh_test.min(), yh_test.max()], "r--", lw=2, label="Ideal (y = x)")
ax.set_xlabel("Actual House Price")
ax.set_ylabel("Predicted House Price")
ax.set_title(f"Actual vs. Predicted House Prices (R² = {house_r2:.4f})")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=150)
buf.seek(0)
house_plot_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
plt.close(fig)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>House Price Prediction Model</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f1f5f9; color: #1e293b; margin: 0; padding: 30px; }
        .container { max-width: 780px; margin: auto; background: #ffffff; border-radius: 12px; padding: 28px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); }
        h1 { margin-top: 0; color: #1d4ed8; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }
        .metrics { display: flex; gap: 16px; margin-bottom: 20px; }
        .metric-box { flex: 1; background: #eff6ff; border-left: 4px solid #2563eb; padding: 14px; border-radius: 6px; }
        .metric-box span { display: block; font-size: 0.85rem; color: #475569; }
        .metric-box strong { font-size: 1.35rem; color: #0f172a; }
        .plot-img { width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 22px; }
        form { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; background: #f8fafc; padding: 18px; border-radius: 8px; border: 1px solid #e2e8f0; }
        label { font-size: 0.85rem; font-weight: 600; color: #334155; display: block; margin-bottom: 4px; }
        input, select { width: 100%; padding: 8px; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }
        button { grid-column: span 2; background: #2563eb; color: white; border: none; padding: 11px; font-size: 1rem; font-weight: 600; border-radius: 6px; cursor: pointer; margin-top: 6px; }
        button:hover { background: #1d4ed8; }
        .result { margin-top: 16px; padding: 14px; background: #dcfce7; border-left: 4px solid #16a34a; color: #14532d; font-weight: 600; border-radius: 6px; font-size: 1.1rem; }
    </style>
</head>
<body>
<div class="container">
    <h1>House Price Prediction Model (Linear Regression)</h1>
    <div class="metrics">
        <div class="metric-box">
            <span>R² Score</span>
            <strong>{{ "%.4f"|format(house_r2) }}</strong>
        </div>
        <div class="metric-box">
            <span>Mean Squared Error (MSE)</span>
            <strong>{{ "{:,.0f}".format(house_mse) }}</strong>
        </div>
    </div>
    <img class="plot-img" src="data:image/png;base64,{{ house_plot }}" alt="Actual vs Predicted">

    <h3>Predict Custom House Price</h3>
    <form method="POST">
        <div><label>Area (sq ft)</label><input type="number" name="area" value="5000" required></div>
        <div><label>Bedrooms</label><input type="number" name="bedrooms" value="3" required></div>
        <div><label>Bathrooms</label><input type="number" name="bathrooms" value="2" required></div>
        <div><label>Stories</label><input type="number" name="stories" value="2" required></div>
        <div><label>Parking Spaces</label><input type="number" name="parking" value="1" required></div>
        <div><label>Main Road</label><select name="mainroad"><option value="yes">Yes</option><option value="no">No</option></select></div>
        <div><label>Air Conditioning</label><select name="airconditioning"><option value="yes">Yes</option><option value="no">No</option></select></div>
        <div><label>Furnishing</label>
            <select name="furnishingstatus">
                <option value="furnished">Furnished</option>
                <option value="semi-furnished">Semi-Furnished</option>
                <option value="unfurnished">Unfurnished</option>
            </select>
        </div>
        <button type="submit">Predict House Price</button>
    </form>
    {% if house_prediction %}
    <div class="result">Estimated House Price: {{ house_prediction }}</div>
    {% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    house_prediction = None
    if request.method == "POST":
        input_dict = {
            "area": float(request.form["area"]),
            "bedrooms": int(request.form["bedrooms"]),
            "bathrooms": int(request.form["bathrooms"]),
            "stories": int(request.form["stories"]),
            "parking": int(request.form["parking"]),
            "mainroad": request.form["mainroad"],
            "guestroom": "no",
            "basement": "no",
            "hotwaterheating": "no",
            "airconditioning": request.form["airconditioning"],
            "prefarea": "no",
            "furnishingstatus": request.form["furnishingstatus"],
        }
        input_df = pd.DataFrame([input_dict])
        input_encoded = pd.get_dummies(input_df).reindex(columns=house_feature_cols, fill_value=0)
        pred_val = house_model.predict(input_encoded)[0]
        house_prediction = f"{pred_val:,.2f}"

    return render_template_string(
        HTML_TEMPLATE,
        house_r2=house_r2,
        house_mse=house_mse,
        house_plot=house_plot_b64,
        house_prediction=house_prediction,
    )

if __name__ == "__main__":
    app.run(debug=True)