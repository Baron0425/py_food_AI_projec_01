from data_loader import load_data
from feature_engineering import build_features
from model import train_knn
from recommender import recommend_menu
from evaluation import evaluate


if __name__ == "__main__":

    menu_names, ingredient_texts, full_data = load_data()

    X_menu, X_ing, menu_vectorizer, ing_vectorizer = build_features(
        menu_names, ingredient_texts
    )

    knn_menu = train_knn(X_menu)
    knn_ing = train_knn(X_ing)

    precision = evaluate(ing_vectorizer, knn_ing, menu_names, full_data)

    print("\nPrecision@3:", round(precision, 2))

    while True:

        query = input("\nSearch Menu: ")

        if query == "exit":
            break

        results = recommend_menu(
            query,
            menu_vectorizer,
            ing_vectorizer,
            knn_menu,
            knn_ing,
            menu_names,
            full_data,
        )

        if not results:
            print("ไม่พบเมนูที่เกี่ยวข้อง")
            continue

        for i, r in enumerate(results):

            print(f"\n#{i+1}", r["menu"], "score:", r["score"])

            print("Ingredients:")
            for ing in r["ingredients"][:5]:
                print("-", ing)

            print("\nMethod:")
            print(r["method"][:300])

            print("-" * 40)
