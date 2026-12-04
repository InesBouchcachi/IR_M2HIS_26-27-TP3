
import re
import math
from collections import Counter




documents = {
    "D1": "machine learning algorithms analyse data",
    "D2": "information retrieval systems search documents",
    "D3": "machine learning improves information retrieval",
    "D4": "search algorithms rank relevant documents",
    "D5": "retrieval systems use ranking algorithms",
    "D6": "data analysis uses machine learning methods",
    "D7": "search engines retrieve web documents",
    "D8": "information systems support data management"
}


def preprocess(text):
    return re.findall(r'\b\w+\b', text.lower())


processed_documents = {
    doc_id: preprocess(text)
    for doc_id, text in documents.items()
}

all_documents = set(documents.keys())
N = len(documents)



print("\n" + "=" * 50)
print("PART 1: BOOLEAN RETRIEVAL MODEL")
print("=" * 50)


# Build inverted index

inverted_index = {}

for doc_id, tokens in processed_documents.items():
    for token in tokens:
        if token not in inverted_index:
            inverted_index[token] = set()

        inverted_index[token].add(doc_id)


print("\nINVERTED INDEX:")

for term in sorted(inverted_index):
    print(term, ":", sorted(inverted_index[term]))


# Boolean operations

def boolean_and(set_a, set_b):
    return set_a & set_b


def boolean_or(set_a, set_b):
    return set_a | set_b


def boolean_not(doc_set):
    return all_documents - doc_set


# Query evaluator with parentheses and precedence

class BooleanQuery:

    def __init__(self, query):
        self.tokens = re.findall(
            r'\b\w+\b|[()]',
            query.lower()
        )
        self.position = 0
        self.trace = []

    def current(self):
        if self.position < len(self.tokens):
            return self.tokens[self.position]
        return None

    def match(self, token):
        if self.current() == token:
            self.position += 1
            return True
        return False

    def parse_or(self):
        result = self.parse_and()

        while self.match("or"):
            right = self.parse_and()
            result = boolean_or(result, right)
            self.trace.append(("OR", result.copy()))

        return result

    def parse_and(self):
        result = self.parse_not()

        while self.match("and"):
            right = self.parse_not()
            result = boolean_and(result, right)
            self.trace.append(("AND", result.copy()))

        return result

    def parse_not(self):
        if self.match("not"):
            result = boolean_not(self.parse_not())
            self.trace.append(("NOT", result.copy()))
            return result

        return self.parse_primary()

    def parse_primary(self):
        if self.match("("):
            result = self.parse_or()

            if not self.match(")"):
                raise ValueError("Missing closing parenthesis")

            return result

        term = self.current()

        if term is None or term in ("and", "or", "not", ")"):
            raise ValueError("Invalid query")

        self.position += 1

        return inverted_index.get(term, set()).copy()

    def evaluate(self):
        result = self.parse_or()

        if self.position != len(self.tokens):
            raise ValueError("Invalid query syntax")

        return result


boolean_queries = [
    "machine AND learning",
    "retrieval AND systems",
    "machine OR retrieval",
    "search AND NOT learning",
    "(machine OR information) AND retrieval"
]


print("\nBOOLEAN QUERY RESULTS:")

for query in boolean_queries:
    evaluator = BooleanQuery(query)
    result = evaluator.evaluate()

    print("\nQuery:", query)
    print("Result:", sorted(result))

    if query == boolean_queries[-1]:
        print("Intermediate results:")

        for operation, result_set in evaluator.trace:
            print(operation, ":", sorted(result_set))




print("\n" + "=" * 50)
print("PART 2: SIMILARITY MEASURES")
print("=" * 50)


# Jaccard similarity

def jaccard_similarity(set_a, set_b):
    union = set_a | set_b

    if not union:
        return 1.0

    intersection = set_a & set_b

    return len(intersection) / len(union)


# Dice similarity

def dice_similarity(set_a, set_b):
    if not set_a and not set_b:
        return 1.0

    intersection = set_a & set_b

    return (2 * len(intersection)) / (len(set_a) + len(set_b))


# Test example

A = {"machine", "learning", "data"}
B = {"machine", "retrieval", "data"}

print("\nTEST JACCARD AND DICE:")

print("Jaccard:", jaccard_similarity(A, B))
print("Dice:", dice_similarity(A, B))


# Compare query with all documents

query = {"machine", "learning", "retrieval"}

jaccard_results = []
dice_results = []

for doc_id, tokens in processed_documents.items():

    doc_set = set(tokens)

    j = jaccard_similarity(query, doc_set)
    d = dice_similarity(query, doc_set)

    jaccard_results.append((doc_id, j))
    dice_results.append((doc_id, d))


def display_ranking(title, results):
    results.sort(key=lambda x: (-x[1], x[0]))

    print("\n" + title)

    for doc_id, score in results:
        print(doc_id, ":", round(score, 4))


display_ranking("JACCARD RANKING - TOP 3", jaccard_results.copy())
display_ranking("DICE RANKING - TOP 3", dice_results.copy())


# Cosine similarity

def dot_product(vector_a, vector_b):
    return sum(a * b for a, b in zip(vector_a, vector_b))


def vector_norm(vector):
    return math.sqrt(sum(x * x for x in vector))


def cosine_similarity(vector_a, vector_b):

    norm_a = vector_norm(vector_a)
    norm_b = vector_norm(vector_b)

    if norm_a == 0 and norm_b == 0:
        return 1.0

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product(vector_a, vector_b) / (norm_a * norm_b)


print("\nCOSINE TEST:")

X = [1, 1, 0]
Y = [1, 0, 1]

print("Cosine similarity:", cosine_similarity(X, Y))



print("\n" + "=" * 50)
print("PART 3: VECTOR SPACE MODEL AND TF-IDF")
print("=" * 50)


# Build vocabulary

vocabulary = sorted({
    term
    for tokens in processed_documents.values()
    for term in tokens
})

print("\nVOCABULARY:")
print(vocabulary)


# Document frequency

df = {}

for term in vocabulary:
    df[term] = sum(
        1 for tokens in processed_documents.values()
        if term in tokens
    )


# IDF calculation

idf = {}

for term in vocabulary:
    idf[term] = math.log(N / df[term])


print("\nIDF VALUES:")

for term in vocabulary:
    print(term, ":", round(idf[term], 4))


# TF-IDF document vectors

document_vectors = {}

for doc_id, tokens in processed_documents.items():

    frequencies = Counter(tokens)

    vector = []

    for term in vocabulary:
        tf = frequencies[term]
        weight = tf * idf[term]
        vector.append(weight)

    document_vectors[doc_id] = vector


# Display TF-IDF matrix

print("\nTF-IDF MATRIX:")

print("Document", *vocabulary)

for doc_id, vector in document_vectors.items():
    print(
        doc_id,
        *[round(value, 3) for value in vector]
    )


# Transform query

tfidf_query = "machine learning retrieval"
query_tokens = preprocess(tfidf_query)

query_frequency = Counter(query_tokens)

query_vector = [
    query_frequency[term] * idf[term]
    for term in vocabulary
]

print("\nQUERY VECTOR:")
print([round(value, 4) for value in query_vector])


# Calculate cosine scores

tfidf_results = []

for doc_id, vector in document_vectors.items():

    score = cosine_similarity(query_vector, vector)

    tfidf_results.append((doc_id, score))


display_ranking("TF-IDF COSINE RANKING - ALL DOCUMENTS",
                tfidf_results.copy())

print("\nTF-IDF TOP 3:")
for doc_id, score in sorted(
    tfidf_results, key=lambda x: (-x[1], x[0])
)[:3]:
    print(doc_id, ":", round(score, 4))


# Scikit-learn validation

print("\nSCIKIT-LEARN VALIDATION:")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

    vectorizer = TfidfVectorizer(
        tokenizer=preprocess,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        use_idf=True,
        smooth_idf=False,
        sublinear_tf=False,
        norm=None
    )

    sklearn_matrix = vectorizer.fit_transform(
        list(documents.values())
    )

    # Scikit-learn uses log(N/df) + 1.
    # Remove the additional 1 to match this assignment.

    vectorizer.idf_ = vectorizer.idf_ - 1

    sklearn_matrix = vectorizer.transform(
        list(documents.values())
    )

    sklearn_query = vectorizer.transform([tfidf_query])

    sklearn_scores = sklearn_cosine(
        sklearn_query,
        sklearn_matrix
    )[0]

    print("\nScikit-learn scores:")

    sklearn_results = []

    for i, score in enumerate(sklearn_scores):
        doc_id = list(documents.keys())[i]
        sklearn_results.append((doc_id, score))
        print(doc_id, ":", round(score, 4))

    display_ranking(
        "SCIKIT-LEARN TOP 3",
        sklearn_results.copy()
    )

except ImportError:
    print("Install scikit-learn to run validation:")
    print("pip install scikit-learn")




print("\n" + "=" * 50)
print("PART 4: BM25 RETRIEVAL MODEL")
print("=" * 50)


# Corpus statistics

document_lengths = {
    doc_id: len(tokens)
    for doc_id, tokens in processed_documents.items()
}

avgdl = sum(document_lengths.values()) / N


print("\nCORPUS STATISTICS:")
print("Number of documents:", N)
print("Document lengths:", document_lengths)
print("Average document length:", avgdl)


# BM25 IDF

def bm25_idf(term):

    frequency = df.get(term, 0)

    if frequency == 0:
        return 0.0

    return math.log(
        1 + (N - frequency + 0.5) / (frequency + 0.5)
    )


# BM25 scoring

def bm25_score(query_tokens, document_tokens, k1, b):

    frequencies = Counter(document_tokens)
    document_length = len(document_tokens)

    score = 0.0

    # Count each distinct query term once
    for term in set(query_tokens):

        tf = frequencies[term]

        if tf == 0:
            continue

        idf_value = bm25_idf(term)

        numerator = tf * (k1 + 1)

        denominator = tf + k1 * (
            1 - b + b * document_length / avgdl
        )

        score += idf_value * (numerator / denominator)

    return score


# BM25 ranking

def bm25_ranking(query_tokens, k1, b):

    results = []

    for doc_id, tokens in processed_documents.items():

        score = bm25_score(
            query_tokens,
            tokens,
            k1,
            b
        )

        results.append((doc_id, score))

    results.sort(key=lambda x: (-x[1], x[0]))

    return results


bm25_query = preprocess("machine learning retrieval")


# Default parameters

bm25_default = bm25_ranking(
    bm25_query,
    k1=1.5,
    b=0.75
)

display_ranking("BM25 - k1=1.5, b=0.75", bm25_default.copy())


# Compare b values

for b_value in [0, 0.75, 1]:

    results = bm25_ranking(
        bm25_query,
        k1=1.5,
        b=b_value
    )

    display_ranking(
        "BM25 - k1=1.5, b=" + str(b_value),
        results
    )


# Compare k1 values

for k1_value in [0.5, 1.5, 2.0]:

    results = bm25_ranking(
        bm25_query,
        k1=k1_value,
        b=0.75
    )

    display_ranking(
        "BM25 - k1=" + str(k1_value) + ", b=0.75",
        results
    )




print("\n" + "=" * 50)
print("PART 5: COMPARATIVE EVALUATION")
print("=" * 50)


comparison_queries = [
    "machine learning",
    "information retrieval",
    "search algorithms",
    "data analysis"
]


for current_query in comparison_queries:

    tokens = preprocess(current_query)
    query_set = set(tokens)

    print("\n" + "-" * 50)
    print("QUERY:", current_query)
    print("-" * 50)


    # Boolean retrieval: all query terms must exist

    boolean_result = all_documents.copy()

    for term in tokens:
        boolean_result &= inverted_index.get(term, set())

    print("\nBOOLEAN:")
    print(sorted(boolean_result))


    # TF-IDF cosine

    query_frequency = Counter(tokens)

    vector = [
        query_frequency[term] * idf[term]
        for term in vocabulary
    ]

    tfidf_ranking = []

    for doc_id, doc_vector in document_vectors.items():

        score = cosine_similarity(vector, doc_vector)

        tfidf_ranking.append((doc_id, score))

    tfidf_ranking.sort(key=lambda x: (-x[1], x[0]))

    print("\nTF-IDF / COSINE:")

    for doc_id, score in tfidf_ranking:
        print(doc_id, ":", round(score, 4))


    # BM25

    bm25_results = bm25_ranking(
        tokens,
        k1=1.5,
        b=0.75
    )

    print("\nBM25:")

    for doc_id, score in bm25_results:
        print(doc_id, ":", round(score, 4))


    # Jaccard and Dice

    jaccard_results = []
    dice_results = []

    for doc_id, doc_tokens in processed_documents.items():

        doc_set = set(doc_tokens)

        j = jaccard_similarity(query_set, doc_set)
        d = dice_similarity(query_set, doc_set)

        jaccard_results.append((doc_id, j))
        dice_results.append((doc_id, d))

    print("\nJACCARD - TOP 3:")
    display_ranking("", jaccard_results[:])
    print("\nDICE - TOP 3:")
    display_ranking("", dice_results[:])



