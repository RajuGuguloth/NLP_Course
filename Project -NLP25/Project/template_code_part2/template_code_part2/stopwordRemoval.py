import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure stopwords are downloaded
nltk.download('stopwords')
nltk.download('punkt')

class StopwordRemoval:
    def __init__(self):
        self.stopwords = set(stopwords.words("english"))

    def fromList(self, text):
        # text is a list of sentences (each a list of tokens)
        if not isinstance(text, list):
            return []

        filtered = []
        for sentence in text:
            if not isinstance(sentence, list):
                continue
            filtered_sentence = [word for word in sentence if isinstance(word, str) and word.lower() not in self.stopwords]
            filtered.append(filtered_sentence)
        return filtered
