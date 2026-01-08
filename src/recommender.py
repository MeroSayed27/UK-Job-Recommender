import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
jobs = pd.read_csv("data\jops.csv")

# Combine skills + description
jobs["text"] = jobs["skills"] + " " + jobs["description"]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
job_vectors = vectorizer.fit_transform(jobs["text"])

def recommend_jobs(user_skills, top_n=3):
    user_vector = vectorizer.transform([user_skills])
    similarity = cosine_similarity(user_vector, job_vectors)
    
    top_indices = similarity[0].argsort()[-top_n:][::-1]
    return jobs.iloc[top_indices][["job_title", "company", "salary"]]

# Example usage
if __name__ == "__main__":
    my_skills = "Python SQL Machine Learning Data Analysis"
    print(recommend_jobs(my_skills))