from flask import *
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
data = pd.read_csv("conv.csv")

@app.route("/", methods=["GET", "POST"])
def home():

    chat = ""

    if request.method == "POST":

        old_chat = request.form["chat"]
        qts = request.form["qts"].strip().lower()

        texts = [qts] + data["question"].str.lower().tolist()

        cv = CountVectorizer()
        vector = cv.fit_transform(texts)

        similarity = cosine_similarity(vector)
        scores = similarity[0][1:]

        data["score"] = scores * 100
        result = data.sort_values(by="score", ascending=False)
        result = result[result.score > 15]

        if len(result) == 0:
            msg = "🤖 Sorry, I couldn't understand. Please contact 7498405040."
        else:
            ans = result.head(1)["answer"].values[0]
            msg = "🤖 " + ans

        new_chat = "You: " + qts + "\n" + msg
        chat = old_chat + "\n" + new_chat

        return render_template("home.html", msg=msg, chat=chat.strip())

    return render_template("home.html")
    

if __name__ == "__main__":
   // app.run(debug=True)