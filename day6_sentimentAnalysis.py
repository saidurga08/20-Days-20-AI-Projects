# Import necessary libraries
import nltk
from nltk.corpus import movie_reviews
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy
from nltk.corpus import stopwords
import random

# Download the nltk data files 
'''nltk.download('movie_reviews')
nltk.download('punkt')''' # A tokeniser for splitting sentences into words
nltk.download('punkt_tab')
'''nltk.download('stopwords')'''
# After downloading these once, comment these lines as we dont want this downloading again

# Preprocess the dataset and extract the features

# This fn converts a list of words into a dictionary where the keys are the words and the values are true. This format is required for nltk to process the features
def extract_features(words):
	return {word: True for word in words}

# Load the movie_reviews dataset from NLTK
documents = [(list(movie_reviews.words(fileid)), category)
			 	for category in movie_reviews.categories()
				for fileid in movie_reviews.fileids(category)]
# Explanation -> movie_reviews.words(fileid): loads the words from each movie review in the dataset; movie_reviews.categories(): returns the 2 categories which is pos and neg

# Shuffle the dataset to ensure random distribution
random.shuffle(documents)

# Prepare the dataset for training and testing
featuresets = [(extract_features(d), c) for (d, c) in documents] # Converts each review into set of features using the extract features function
train_set, test_set = featuresets[:1600], featuresets[1600:]

# Train the Naive Bayes Classifier
classifier = NaiveBayesClassifier.train(train_set)

# Evaluate the classifier on the test set
accuracy = nltk_accuracy(classifier, test_set)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Show the most informative features
classifier.show_most_informative_features(10) # basically shows the top 10 words that provide the most info for distinguishing between positive and negative reviews

# Test on new input sentences
def analyze_sentiment(text):
	# Tokenize and remove stopwords
	words = nltk.word_tokenize(text)
	words = [word for word in words if word.lower() not in stopwords.words('english')]

	# Predict sentiment
	features = extract_features(words)
	return classifier.classify(features)

# Test the classifier with some custom text inputs
test_sentences = [
	"This movie is absolutely fantastic! The acting, the story, everything was amazing!",
	"I hated this movie. It was a waste of time and money.",
	"The plot was a bit dull, but the performances were great.",
	"I have mixed feelings about this film. It was okay, not great but not terrible either."
]

for sentence in test_sentences:
	print(f"Sentence: {sentence}")
	print(f"Predicted sentiment: {analyze_sentiment(sentence)}")
	print()