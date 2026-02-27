# Import libraries
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample dataset
data = {'movie_id': [1, 2, 3, 4, 5],
        'title': ['The Matrix', 'John Wick', 'The Godfather', 'Pulp Fiction', 'The Dark Knight'],
        'genre': ['Action, Sci-Fi', 'Action, Thriller', 'Crime, Drama', 'Crime, Drama', 'Action, Crime, Drama']}

# Convert the dataset into a dataframe
df = pd.DataFrame(data)

# Display the dataset
print("Movie Data: ")
print(df)

# Define a TF-IDF Vectorizer to transform the genre text into vectors
tfidf = TfidfVectorizer(stop_words='english')

# Fit and transform the genre column into a matrix of TF-IDF features
tfidf_matrix = tfidf.fit_transform(df['genre']) # Each row in this matrix represents a movie and each col represents a genre related to it. The values are the tf-idf scores, which way the weight of the word depending on how much it is repeated indicating how important each word is in each movie genre description

# Compute the cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix) # Computes the cosine similarity between all the movies based on genre vectors

# Function to recommend movies based on cosine simiarities
def get_recommendations(title, cosine_sim=cosine_sim):
	# Get the index of the movie that matches the title
	idx = df[df['title'] == title].index[0]

	# Get the pairwise similarity scores of all movies with that movie
	sim_scores = list(enumerate(cosine_sim[idx]))

	# Sort the movies based on the similarity scores
	sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

	# Get the indices of the 2 most similar movies 
	sim_scores = sim_scores[1:3]

	# Get the movie indices
	movie_indices = [i[0] for i in sim_scores]

	# Return the titles of the most similar movies
	return df['title'].iloc[movie_indices]

# Test the recommendation system with an example
movie_title = 'The Matrix'
recommended_movies = get_recommendations(movie_title)
print(f"Movie recommended for '{movie_title}':")
for movie in recommended_movies:
	print(movie)