import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("conv.csv")

print("======================================")
print("🤖 Welcome to KC Classes Chatbot")
print("Type 'q' to exit")
print("======================================")

while True:
    qts = input("You: ").strip().lower()

    if qts == "q":
        print("Chatbot: Thank you! Have a great day 😊")
        break

    texts = [qts] + data["question"].str.lower().tolist()

    cv = CountVectorizer()
    vector = cv.fit_transform(texts)

    similarity = cosine_similarity(vector)
    scores = similarity[0][1:]

    data["score"] = scores * 100

    result = data.sort_values(by="score", ascending=False)
    result = result[result.score > 15]

    if len(result) == 0:
        print("Chatbot: Sorry, I couldn't understand. Please contact 7498405040.")
    else:
        ans = result.head(1)["answer"].values[0]
        print("Chatbot:", ans)