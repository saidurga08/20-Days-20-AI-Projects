# Import the Regular Expressions module
import re

# Create a dictionary that maps certain keywords to its predefined responses
responses = {
	"hello": "Hi there! How can I assist you today?",
    "hi": "Hello! How can I help you?",
    "how are you": "I'm just a bot, but I'm doing great! How about you?",
    "what is your name": "I'm a chatbot created to assist you.",
    "help": "Sure, I'm here to help. What do you need assistance with?",
    "bye": "Goodbye! Have a great day!",
    "thank you": "You're welcome! I'm happy to help.",
    "default": "I'm not sure I understand. Could you please rephrase?"
}

# Create the chatbot function that maps the keywords to the response
def chatbot_response(user_input):
	user_input = user_input.lower()
	for keywords in responses:
		if re.search(keywords, user_input):
			return responses[keywords]
	return responses["default"]

# Create the main function to get and process the user input 
def chatbot():
	print("Chatbot: Hello! I'm here to assist you. (type 'bye' to exit)")
	while True:
		user_input = input("You: ")
		if user_input.lower() == 'bye':
			print("Chatbot: Goodbye! Have a great day!")
			break
		response = chatbot_response(user_input)
		print(f"Chatbot: {response}")

chatbot()
