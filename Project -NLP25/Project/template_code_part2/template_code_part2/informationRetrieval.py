# informationRetrieval.py

from util import *
import math
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import time

class InformationRetrieval:

    def __init__(self, lsa=False, n_components=100):
        # Store document vectors and metadata
        self.doc_vectors = {}
        self.doc_lengths = {}
        self.docIDs = []
        self.vocab = set()
        self.word_doc_freq = defaultdict(int)  # Document Frequency of each word
        self.lsa = lsa
        self.n_components = n_components
        # For LSA
        self.vectorizer = None
        self.svd = None
        self.doc_lsa = None
        self.doc_id_map = None

    def buildIndex(self, docs, docIDs):
        start_time = time.time()
        """
        Build an index from the documents using TF-IDF or LSA.

        Parameters
        ----------
        docs : list
            List of documents where each document is a list of sentences, and each sentence is a list of tokens.
        docIDs : list
            List of document IDs corresponding to the documents.
        """
        self.docIDs = list(map(int, docIDs))
        total_docs = len(self.docIDs)

        if self.lsa:
            # Flatten docs to strings for vectorizer
            doc_texts = [" ".join([" ".join(sent) for sent in doc]) for doc in docs]
            self.vectorizer = TfidfVectorizer()
            X = self.vectorizer.fit_transform(doc_texts)
            self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
            self.doc_lsa = self.svd.fit_transform(X)
            self.doc_id_map = {i: doc_id for i, doc_id in enumerate(self.docIDs)}
        else:
            # Step 1: Build Term Frequency (TF)
            tf = defaultdict(lambda: defaultdict(int))
            for doc, docID in zip(docs, self.docIDs):
                for sentence in doc:
                    for word in sentence:
                        tf[docID][word] += 1
                        self.vocab.add(word)

            # Step 2: Build Document Frequency (DF)
            for word in self.vocab:
                self.word_doc_freq[word] = sum(1 for docID in self.docIDs if tf[docID].get(word, 0) > 0)

            # Step 3: Build TF-IDF Vectors
            for docID in self.docIDs:
                vec = {}
                length = 0
                for word in tf[docID]:
                    idf = math.log((total_docs + 1) / (self.word_doc_freq[word] + 1)) + 1
                    tfidf = tf[docID][word] * idf
                    vec[word] = tfidf
                    length += tfidf ** 2
                length = math.sqrt(length)
                self.doc_vectors[docID] = vec
                self.doc_lengths[docID] = length
        end_time = time.time()
        print(f"Index building time: {end_time - start_time:.2f} seconds")

    def rank(self, queries):
        start_time = time.time()
        """
        Rank the documents for each query based on cosine similarity (LSA or VSM).

        Parameters
        ----------
        queries : list
            List of queries where each query is a list of sentences, and each sentence is a list of tokens.

        Returns
        -------
        list
            A list where each element is a list of document IDs ranked for a query.
        """
        doc_IDs_ordered = []
        total_docs = len(self.docIDs)

        if self.lsa:
            for query in queries:
                query_text = " ".join([" ".join(sent) for sent in query])
                query_vec = self.vectorizer.transform([query_text])
                query_lsa = self.svd.transform(query_vec)
                sims = cosine_similarity(query_lsa, self.doc_lsa)[0]
                ranked_indices = sims.argsort()[::-1]
                ranked_docs = [self.doc_id_map[i] for i in ranked_indices]
                doc_IDs_ordered.append(ranked_docs)
        else:
            for query in queries:
                print("\nRaw Query:", query)

                # Step 1: Build Query TF
                query_tf = defaultdict(int)
                for sentence in query:
                    for word in sentence:
                        query_tf[word] += 1
                print("Query TF:", dict(query_tf))


                # Step 2: Build Query TF-IDF Vector
                query_vec = {}
                query_length = 0
                for word, freq in query_tf.items():
                    if word in self.word_doc_freq:
                        idf = math.log((total_docs + 1) / (self.word_doc_freq[word] + 1)) + 1
                        tfidf = freq * idf
                        query_vec[word] = tfidf
                        query_length += tfidf ** 2
                # query_length = math.sqrt(query_length)
                print("Query TF-IDF vector:", query_vec)
                print("Query Vector Length:", query_length)

                # Step 3: Compute Cosine Similarity
                scores = defaultdict(float)
                for docID in self.docIDs:
                    score = 0
                    for word, weight in query_vec.items():
                        score += weight * self.doc_vectors[docID].get(word, 0)
                    if self.doc_lengths[docID] != 0 and query_length != 0:
                        scores[docID] = score / (self.doc_lengths[docID] * query_length)

                # Step 4: Rank documents
                ranked_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                doc_IDs_ordered.append([docID for docID, score in ranked_docs])
        end_time = time.time()
        print(f"Ranking time: {end_time - start_time:.2f} seconds")

        return doc_IDs_ordered
    def print_tfidf_example(self, docs, docIDs, query):
        # Build index as usual
        self.buildIndex(docs, docIDs)
        # Build vocabulary
        vocab = sorted(list(self.vocab))
        print("Vocabulary:", vocab)
        # Print TF-IDF vectors for each document
        print("TF-IDF Matrix:")
        for docID in docIDs:
            vec = [round(self.doc_vectors[int(docID)].get(word, 0), 3) for word in vocab]
            print(f"d{docID}: {vec}")
        # Build query vector
        from collections import defaultdict
        query_tf = defaultdict(int)
        for sentence in query:
            for word in sentence:
                query_tf[word] += 1
        query_vec = {}
        total_docs = len(self.docIDs)
        for word, freq in query_tf.items():
            if word in self.word_doc_freq:
                idf = math.log((total_docs + 1) / (self.word_doc_freq[word] + 1)) + 1
                tfidf = freq * idf
                query_vec[word] = tfidf
        query_vec_list = [round(query_vec.get(word, 0), 3) for word in vocab]
        print("Query TF-IDF Vector:", query_vec_list)
        # Compute cosine similarity
        def cosine_sim(vec1, vec2):
            dot = sum(a*b for a, b in zip(vec1, vec2))
            norm1 = math.sqrt(sum(a*a for a in vec1))
            norm2 = math.sqrt(sum(b*b for b in vec2))
            return dot / (norm1 * norm2) if norm1 and norm2 else 0.0
        print("Similarity Scores:")
        for docID in docIDs:
            doc_vec = [self.doc_vectors[int(docID)].get(word, 0) for word in vocab]
            score = cosine_sim(query_vec_list, doc_vec)
            print(f"d{docID}: {score:.4f}")
    

