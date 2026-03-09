import random

def evaluate(ing_vectorizer, knn_ing, menu_names, full_data):

    total_queries = 30
    k = 3
    precision_scores = []

    for idx in random.sample(range(len(menu_names)), total_queries):

        ingredients = full_data[idx]["ingredients"]

        query = " ".join(ingredients[:3])

        query_vec = ing_vectorizer.transform([query])
        distances, indices = knn_ing.kneighbors(query_vec, n_neighbors=k)

        relevant = 0

        for i in indices[0]:

            menu_ingredients = " ".join(full_data[i]["ingredients"])

            if any(word in menu_ingredients for word in query.split()):
                relevant += 1

        precision_k = relevant / k
        precision_scores.append(precision_k)

    avg_precision = sum(precision_scores) / len(precision_scores)

    return avg_precision
