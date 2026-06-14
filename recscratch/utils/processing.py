import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def content_processing(link_folder, content_file, list_content_col = []):
    """Load and preprocess item content/metadata CSV.

    Args:
        link_folder: Path to the folder containing the CSV file.
        content_file: Name of the CSV file.
        list_content_col: Optional list of columns to keep.

    Returns:
        DataFrame with content data.
    """
    content_items = pd.read_csv(link_folder+'/'+content_file)
    content_items = content_items.fillna('')
    if list_content_col != []:
        content_items = content_items[list_content_col]
    return content_items


def rating_processing(link_folder, rating_file, user_col, item_col, rating_col, split_size = None, seed = None):
    """Load rating CSV and optionally split into train/test sets.

    Args:
        link_folder: Path to the folder containing the CSV file.
        rating_file: Name of the CSV file.
        user_col: Name of the user ID column.
        item_col: Name of the item ID column.
        rating_col: Name of the rating column.
        split_size: If provided, train/test split ratio (train_size).
        seed: Random seed for reproducibility.

    Returns:
        DataFrame or tuple of (train_df, test_df).
    """
    ratings = pd.read_csv(link_folder+"/"+rating_file)
    ratings = ratings[[user_col, item_col, rating_col]]
    ratings = ratings.rename(columns={user_col: "userid", item_col: "itemid", rating_col: "rating"})

    if split_size:
        return train_test_split(ratings, train_size=split_size, random_state=seed)
    return ratings


def load_movielens(data_dir: str = "data_example/Movielens/ml-latest-small"):
    """Convenience loader for the MovieLens small dataset.

    Args:
        data_dir: Path to the ml-latest-small directory.

    Returns:
        Dict with keys:
            'ratings': DataFrame with userid, itemid, rating, timestamp
            'movies': DataFrame with movie metadata
    """
    ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    ratings = ratings.rename(columns={
        "userId": "userid",
        "movieId": "itemid",
    })

    movies = None
    movies_path = os.path.join(data_dir, "movies_metadata_test.csv")
    if os.path.exists(movies_path):
        movies = pd.read_csv(movies_path)

    return {"ratings": ratings, "movies": movies}


def load_book_dataset(data_dir: str = "data_example/Book"):
    """Convenience loader for the Book-Crossing dataset.

    Args:
        data_dir: Path to the Book directory.

    Returns:
        Dict with keys:
            'ratings': DataFrame with userid, itemid, rating
            'books': DataFrame with book metadata
            'users': DataFrame with user demographics
    """
    ratings = pd.read_csv(os.path.join(data_dir, "Ratings.csv"))
    ratings = ratings.rename(columns={
        "User-ID": "userid",
        "ISBN": "itemid",
        "Book-Rating": "rating",
    })

    books = None
    books_path = os.path.join(data_dir, "Books.csv")
    if os.path.exists(books_path):
        books = pd.read_csv(books_path)
        books = books.rename(columns={
            "ISBN": "itemid",
            "Book-Title": "title",
            "Book-Author": "author",
            "Year-Of-Publication": "year",
            "Publisher": "publisher",
        })

    users = None
    users_path = os.path.join(data_dir, "Users.csv")
    if os.path.exists(users_path):
        users = pd.read_csv(users_path)
        users = users.rename(columns={"User-ID": "userid"})

    return {"ratings": ratings, "books": books, "users": users}
