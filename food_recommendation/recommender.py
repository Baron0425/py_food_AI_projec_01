def recommend_menu(
    query,
    menu_vectorizer,
    ing_vectorizer,
    knn_menu,
    knn_ing,
    menu_names,
    full_data,
    top_k=3,
):

    results = []
    query = query.strip()
    query_words = query.split()

    # ค้นหาชื่อเมนู
    if query in menu_names:

        query_vec = menu_vectorizer.transform([query])
        distances, indices = knn_menu.kneighbors(query_vec, n_neighbors=top_k)

        for i, idx in enumerate(indices[0]):

            score = 1 - distances[0][i]

            results.append({
                "menu": menu_names[idx],
                "score": round(score,2),
                "ingredients": full_data[idx]["ingredients"],
                "method": full_data[idx]["method"],
            })

        return results

    # หาเมนูที่มีวัตถุดิบตรง
    candidate_idx = []

    for i, data in enumerate(full_data):

        ingredients = " ".join(data["ingredients"])

        if any(word in ingredients for word in query_words):
            candidate_idx.append(i)

    if not candidate_idx:
        print("ไม่พบวัตถุดิบนี้ใน dataset")
        return []

    # ใช้ KNN จัดอันดับ
    query_vec = ing_vectorizer.transform([query])
    distances, indices = knn_ing.kneighbors(query_vec, n_neighbors=10)

    for i, idx in enumerate(indices[0]):

        if idx not in candidate_idx:
            continue

        score = 1 - distances[0][i]

        results.append({
            "menu": menu_names[idx],
            "score": round(score,2),
            "ingredients": full_data[idx]["ingredients"],
            "method": full_data[idx]["method"],
        })

        if len(results) == top_k:
            break

    return results
