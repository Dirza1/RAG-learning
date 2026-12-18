import json

def loading_file() -> dict:
    with open("data/movies.json","r") as f:
        dataset: dict = json.load(f)
        return dataset

def seatch_keyword(dataset: dict, keyword: str) -> list:
    results:list = []

    for movie in dataset["movies"]:
        if keyword in movie["title"]:
            results.append(movie["title"])
    return results

