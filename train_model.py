import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

data = {
    "text": [
        "stock market rises sharply","company profits increased","economy is growing fast",
        "share market crashes today","business revenue increased","financial growth in companies",
        "startup raises funding","bank interest rates increased","inflation affects economy","trade market expansion",

        "team won the cricket match","football match was exciting","player scored a century",
        "india wins the match","tournament final was thrilling","goal scored in last minute",
        "tennis champion wins title","match highlights released","olympics games begin","athlete breaks record",

        "government passed new law","election results announced","parliament session held",
        "minister gave speech","new policy introduced","president addressed nation",
        "political debate ongoing","bill approved in parliament","government decision criticized","vote counting begins",

        "new movie released","actor won award","film gets good reviews",
        "celebrity wedding news","music album released","actor performance praised",
        "director announces new film","box office collection high","tv show becomes popular","cinema industry updates",

        "heavy rain expected today","thunderstorm warning issued","cyclone alert in coastal areas",
        "weather forecast predicts rain","temperature drops suddenly","storm approaching city",
        "flood warning announced","monsoon season begins","heatwave affects region","cloudy weather expected"
    ],
    "category": (
        ["Business"] * 10 +
        ["Sports"] * 10 +
        ["Politics"] * 10 +
        ["Entertainment"] * 10 +
        ["Weather"] * 10
    )
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
X = vectorizer.fit_transform(df["text"])
y = df["category"]

model = MultinomialNB()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained successfully!")
