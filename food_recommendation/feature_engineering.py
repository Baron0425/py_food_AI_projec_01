from sklearn.feature_extraction.text import CountVectorizer

def build_features(menu_names, ingredient_texts):

    menu_vectorizer = CountVectorizer(ngram_range=(1,2))
    ingredient_vectorizer = CountVectorizer(ngram_range=(1,2))

    X_menu = menu_vectorizer.fit_transform(menu_names)
    X_ing = ingredient_vectorizer.fit_transform(ingredient_texts)

    return X_menu, X_ing, menu_vectorizer, ingredient_vectorizer
