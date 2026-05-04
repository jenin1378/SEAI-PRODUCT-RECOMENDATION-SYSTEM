from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
final_sim = pickle.load(open("model.pkl", "rb"))
items_list = pickle.load(open("items.pkl", "rb"))

def recommend(item_id, top_n=5):
    try:
        item_id = int(item_id)
        idx = items_list.index(item_id)
    except:
        return []

    scores = list(enumerate(final_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return [items_list[i[0]] for i in scores[1:top_n+1]]

@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []

    if request.method == "POST":
        item_id = request.form["item_id"]
        recommendations = recommend(item_id)

    return render_template("index.html", recommendations=recommendations, items=items_list[:100])

if __name__ == "__main__":
    app.run(debug=True)
