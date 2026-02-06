from flask import Flask, request, jsonify, render_template_string
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

app = Flask(__name__)

# -----------------------
# Dataset
# -----------------------
data = {
    'square_feet': [800, 1000, 1200, 1400, 1500, 1600, 1800, 2000, 2200, 2500, 2800, 3000, 3500, 4000],
    'plot_cents': [4, 5, 6, 7, 7, 8, 8, 10, 10, 12, 15, 16, 18, 20],
    'budget': [15, 20, 25, 28, 30, 32, 35, 40, 45, 50, 60, 65, 75, 90],
    'house_type': ['Single Story', 'Single Story', 'Single Story', 'Single Story', 
                   'Duplex', 'Duplex', 'Duplex', 'Duplex', 'Villa', 'Villa', 
                   'Villa', 'Villa', 'Villa', 'Luxury Villa'],
    'material_cost': [10, 12, 15, 17, 18, 20, 22, 25, 28, 30, 35, 38, 42, 50]
}

df = pd.DataFrame(data)

# -----------------------
# Train Models
# -----------------------
X = df[['square_feet', 'plot_cents', 'budget']]
y_house = df['house_type']
y_cost = df['material_cost']

house_model = DecisionTreeClassifier()
house_model.fit(X, y_house)

cost_model = LinearRegression()
cost_model.fit(X, y_cost)

# -----------------------
# Home Route with HTML Form
# -----------------------
@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    if request.method == 'POST':
        try:
            square_feet = float(request.form['square_feet'])
            plot_cents = float(request.form['plot_cents'])
            budget = float(request.form['budget'])

            input_df = pd.DataFrame({'square_feet':[square_feet], 
                                     'plot_cents':[plot_cents], 
                                     'budget':[budget]})
            house_type = house_model.predict(input_df)[0]
            material_cost = cost_model.predict(input_df)[0]

            result = {
                'house_type': house_type,
                'material_cost_lakhs': round(material_cost, 2)
            }

        except Exception as e:
            result = {'error': str(e)}

    # Simple HTML form
    html = """
    <h2>House Recommendation AI</h2>
    <form method="POST">
      Square Feet: <input type="number" name="square_feet" required><br><br>
      Plot Size (cents): <input type="number" name="plot_cents" required><br><br>
      Budget (lakhs): <input type="number" name="budget" required><br><br>
      <input type="submit" value="Get Recommendation">
    </form>
    {% if result %}
      <h3>Recommended House Type: {{ result.house_type }}</h3>
      <h3>Estimated Material Cost: {{ result.material_cost_lakhs }} lakhs</h3>
    {% endif %}
    """
    return render_template_string(html, result=result)

# -----------------------
# API Route (POST JSON)
# -----------------------
@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.json
        square_feet = float(data.get('square_feet'))
        plot_cents = float(data.get('plot_cents'))
        budget = float(data.get('budget'))

        input_df = pd.DataFrame({'square_feet':[square_feet], 
                                 'plot_cents':[plot_cents], 
                                 'budget':[budget]})

        house_type = house_model.predict(input_df)[0]
        material_cost = cost_model.predict(input_df)[0]

        return jsonify({
            'house_type': house_type,
            'material_cost_lakhs': round(material_cost, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

# -----------------------
# Run Flask
# -----------------------
if __name__ == '__main__':
    app.run(debug=True)
