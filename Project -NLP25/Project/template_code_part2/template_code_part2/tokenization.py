from util import *

# Add your import statements here
from util import *
import nltk
from nltk.tokenize import TreebankWordTokenizer  # Import Penn Treebank Tokenizer

class Tokenization():

    def naive(self, text):
        """
        Tokenization using a Naive Approach

        Parameters
        ----------
        arg1 : list
            A list of strings where each string is a single sentence

        Returns
        -------
        list
            A list of lists where each sub-list is a sequence of tokens
        """

        #tokenizedText = None

        #Fill in code here
        tokenizedText = [sentence.split() for sentence in text] # Split sentences into words

        return tokenizedText
    def pennTreeBank(self, text):
        """
        Tokenization using the Penn Tree Bank Tokenizer

        Parameters
        ----------
        arg1 : list
            A list of strings where each string is a single sentence

        Returns
        -------
        list
            A list of lists where each sub-list is a sequence of tokens
        """

        #tokenizedText = None

        #Fill in code here
        tokenizer = TreebankWordTokenizer()  # Create a tokenizer object
        tokenizedText = [tokenizer.tokenize(sentence) for sentence in text]  # Tokenize each sentence

        return tokenizedText