# from util import *

# # Add your import statements here





import re
import nltk
from nltk.tokenize import sent_tokenize

class SentenceSegmentation:

    def naive(self, text):
        """
        Sentence Segmentation using a Naive Approach

        Parameters
        ----------
        text : str
            A string containing multiple sentences.

        Returns
        -------
        list
            A list of strings where each string is a separate sentence.
        """

        # Set of known abbreviations to avoid incorrect splits
        abbreviations = {"Mr.", "Mrs.", "Dr.", "Ms.", "Prof.", "Inc.", "Ltd.", "Jr.", "Sr.", "vs.", "e.g.", "i.e."}

        # Splitting the text using regex while preserving abbreviations
        split_text = re.split(r'([.!?])\s+', text)  # Retain delimiters in capturing groups
        sentences, temp = [], ""

        for segment in split_text:
            temp += segment.strip() + " "
            if segment in {".", "!", "?"} and temp.strip() not in abbreviations:
                sentences.append(temp.strip())
                temp = ""

        if temp.strip():
            sentences.append(temp.strip())

        return sentences

    def punkt(self, text):
        """
        Sentence Segmentation using the Punkt Tokenizer

        Parameters
        ----------
        text : str
            A string containing multiple sentences.

        Returns
        -------
        list
            A list of strings where each string is a separate sentence.
        """

        nltk.download('punkt', quiet=True)  # Ensure Punkt tokenizer is available
        return sent_tokenize(text)
