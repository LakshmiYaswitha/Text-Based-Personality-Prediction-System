import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')

# Load dataset
df = pd.read_csv("mbti_1.csv")

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()
    words = [w for w in words if w not in stop_words]

    return " ".join(words)

df["clean_posts"] = df["posts"].apply(clean_text)

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_posts"])
y = df["type"]

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X, y)


mbti_details = {

"INTJ": {
"full":"Introverted Intuitive Thinking Judging",
"desc":"Logical and strategic thinkers. They like planning for the future and working independently."
},

"INTP": {
"full":"Introverted Intuitive Thinking Perceiving",
"desc":"Analytical and curious people who enjoy solving complex problems and learning new ideas."
},

"ENTJ": {
"full":"Extraverted Intuitive Thinking Judging",
"desc":"Natural leaders who are confident and good at organizing people and projects."
},

"ENTP": {
"full":"Extraverted Intuitive Thinking Perceiving",
"desc":"Creative and energetic individuals who enjoy debating ideas and exploring possibilities."
},

"INFJ": {
"full":"Introverted Intuitive Feeling Judging",
"desc":"Quiet and caring individuals who understand emotions and like helping others."
},

"INFP": {
"full":"Introverted Intuitive Feeling Perceiving",
"desc":"Idealistic and creative people who value emotions and personal values."
},

"ENFJ": {
"full":"Extraverted Intuitive Feeling Judging",
"desc":"Friendly and supportive individuals who motivate and guide others."
},

"ENFP": {
"full":"Extraverted Intuitive Feeling Perceiving",
"desc":"Energetic and imaginative people who enjoy socializing and new experiences."
},

"ISTJ": {
"full":"Introverted Sensing Thinking Judging",
"desc":"Responsible and organized individuals who follow rules and traditions."
},

"ISFJ": {
"full":"Introverted Sensing Feeling Judging",
"desc":"Kind and loyal people who care deeply about family and responsibilities."
},

"ESTJ": {
"full":"Extraverted Sensing Thinking Judging",
"desc":"Practical and hardworking individuals who like structure and discipline."
},

"ESFJ": {
"full":"Extraverted Sensing Feeling Judging",
"desc":"Warm and social people who enjoy helping others and maintaining harmony."
},

"ISTP": {
"full":"Introverted Sensing Thinking Perceiving",
"desc":"Practical problem solvers who enjoy working with tools and technology."
},

"ISFP": {
"full":"Introverted Sensing Feeling Perceiving",
"desc":"Quiet and artistic individuals who enjoy creativity and freedom."
},

"ESTP": {
"full":"Extraverted Sensing Thinking Perceiving",
"desc":"Active and energetic individuals who enjoy action and challenges."
},

"ESFP": {
"full":"Extraverted Sensing Feeling Perceiving",
"desc":"Fun loving and social individuals who enjoy entertaining others."
}

}
mbti_extra = {

"INFJ":{
"strengths":"✔ Empathetic 🤝 ✔ Insightful 🔍 ✔ Creative 🎨",
"weakness":"✔ Sensitive 💭 ✔ Perfectionist 📏",
"career":"✔ Counselor 👩‍⚕️ ✔ Teacher 👩‍🏫 ✔ Writer ✍️"
},

"INTJ":{
"strengths":"✔ Strategic 🎯 ✔ Logical 🧠 ✔ Independent 🚀",
"weakness":"✔ Overthinking 🤔 ✔ Perfectionist 📊",
"career":"✔ Engineer 👨‍💻 ✔ Scientist 🔬 ✔ Analyst 📈"
},

"INFP":{
"strengths":"✔ Imaginative 🌈 ✔ Loyal ❤️ ✔ Kind 🤗",
"weakness":"✔ Emotional 😢 ✔ Idealistic 🌍",
"career":"✔ Artist 🎨 ✔ Writer ✍️ ✔ Designer 🖌️"
},

"ENTP":{
"strengths":"✔ Innovative 💡 ✔ Energetic ⚡ ✔ Curious 🔍",
"weakness":"✔ Argumentative 🗣️ ✔ Distracted 📱",
"career":"✔ Entrepreneur 💼 ✔ Marketer 📊 ✔ Developer 💻"
},

"ENFP":{
"strengths":"✔ Friendly 😊 ✔ Creative 🎨 ✔ Enthusiastic 🔥",
"weakness":"✔ Disorganized 📂 ✔ Emotional 💭",
"career":"✔ Teacher 👩‍🏫 ✔ Actor 🎭 ✔ Journalist 📰"
},

"ISTJ":{
"strengths":"✔ Responsible 📋 ✔ Organized 📁 ✔ Reliable ✔",
"weakness":"✔ Rigid 📏 ✔ Serious 😐",
"career":"✔ Accountant 💰 ✔ Manager 📊 ✔ Officer 👮"
},

"ISFJ":{
"strengths":"✔ Caring ❤️ ✔ Loyal 🤝 ✔ Supportive 😊",
"weakness":"✔ Shy 😶 ✔ Self-critical 📉",
"career":"✔ Nurse 👩‍⚕️ ✔ Teacher 👩‍🏫 ✔ Helper 🤝"
},

"ENTJ":{
"strengths":"✔ Leadership 👑 ✔ Confidence 💪 ✔ Planning 📊",
"weakness":"✔ Dominating ⚠️ ✔ Impatient ⏳",
"career":"✔ CEO 💼 ✔ Manager 📊 ✔ Leader 👑"
},

"INTP":{
"strengths":"✔ Analytical 🧠 ✔ Logical 🔍 ✔ Curious 📚",
"weakness":"✔ Overthinking 🤯 ✔ Socially quiet 🤫",
"career":"✔ Programmer 💻 ✔ Scientist 🔬 ✔ Researcher 📊"
},

"ENFJ":{
"strengths":"✔ Supportive 🤝 ✔ Motivating 🔥 ✔ Friendly 😊",
"weakness":"✔ Emotional 💭 ✔ Overhelping ⚠️",
"career":"✔ Coach 🏆 ✔ Teacher 👩‍🏫 ✔ Leader 👑"
}

}
extrovert_words = [
"people","friends","team","party","social",
"group","talk","meeting","leadership",
"communication","events","discussion",
"presentation","together","crowd"
]


def predict_personality(text):

    cleaned = clean_text(text)

    vec = vectorizer.transform([cleaned])

    personality = model.predict(vec)[0]


    # Smart Extrovert Correction
    score = 0

    for word in extrovert_words:
        if word in cleaned:
            score +=1


    if score >=3:
        personality = "E" + personality[1:]


    info = mbti_details.get(personality)
    extra = mbti_extra.get(personality)


    if info:
        full = info["full"]
        description = info["desc"]
    else:
        full="Unknown"
        description="Not Available"


    if extra:
        strengths=extra["strengths"]
        weakness=extra["weakness"]
        career=extra["career"]
    else:
        strengths="Not Available"
        weakness="Not Available"
        career="Not Available"


    return personality, full, description, strengths, weakness, career