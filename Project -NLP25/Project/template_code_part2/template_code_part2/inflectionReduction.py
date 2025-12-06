# from util import *

# # Add your import statements here





from util import *
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet

# Ensure necessary resources are downloaded
nltk.download('wordnet')
nltk.download('omw-1.4')

class InflectionReduction:
    def __init__(self, method="lemmatization"):
        """
        Initialize InflectionReduction with a chosen method: 'stemming' or 'lemmatization'.
        Default is lemmatization.
        """
        self.method = method
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    def reduce(self, text):
        """
        Applies stemming or lemmatization to a list of tokenized sentences.

        Parameters
        ----------
        text : list
            A list of lists where each sub-list is a sequence of tokens
            representing a sentence.

        Returns
        -------
        list
            A list of lists where each sub-list is a sequence of
            stemmed/lemmatized tokens representing a sentence.
        """

        reducedText = []  # Store processed sentences

        if not isinstance(text, list):
            print("⚠️ Warning: Expected a list of lists but received invalid input in reduce()")
            return []  # Return empty list if input is not in expected format

        for sentence in text:
            if not isinstance(sentence, list):
                print("⚠️ Warning: Expected a list of tokens but found invalid sentence format.")
                reducedText.append([])
                continue

            if self.method == "stemming":
                processed_sentence = [self.stemmer.stem(word.lower()) for word in sentence]
            else:  # Default to lemmatization
                processed_sentence = [self.lemmatizer.lemmatize(word.lower(), pos='v') for word in sentence]


            reducedText.append(processed_sentence)

        return reducedText

# inflectionReduction.py

# # inflectionReduction.py

# import nltk
# from nltk.stem import WordNetLemmatizer

# # Download WordNet once if not already
# nltk.download('wordnet')
# nltk.download('omw-1.4')

# class InflectionReduction:

#     def reduce(self, text):
#         """
#         Performs lemmatization to reduce words to their base form.

#         Parameters
#         ----------
#         text : list of list
#             A list of sentences, each sentence being a list of tokens.

#         Returns
#         -------
#         list of list
#             Lemmatized tokens in the same structure.
#         """
#         lemmatizer = WordNetLemmatizer()
#         lemmatized_sentences = []
#         for sentence in text:
#             lemmatized_sentence = [lemmatizer.lemmatize(word) for word in sentence]
#             lemmatized_sentences.append(lemmatized_sentence)
#         return lemmatized_sentences

