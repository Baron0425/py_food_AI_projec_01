from datasets import load_dataset
import re

def load_data():

    print("Loading dataset...")
    dataset = load_dataset("pythainlp/thai_food_v1.0")

    menu_names = []
    ingredient_texts = []
    full_data = []

    for data in dataset["train"]:

        menu = data.get("name", "").strip()
        text = data.get("text", "")

        if not menu or not text:
            continue

        ingredients = re.findall(r"-\s*(.+)", text)
        ingredients = [i.strip() for i in ingredients]

        ingredients_str = " ".join(ingredients)

        menu_names.append(menu)
        ingredient_texts.append(ingredients_str)

        full_data.append({
            "menu": menu,
            "ingredients": ingredients,
            "method": text
        })

    print("Total menus:", len(menu_names))

    return menu_names, ingredient_texts, full_data
