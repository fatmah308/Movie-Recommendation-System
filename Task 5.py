import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score
from sklearn.decomposition import TruncatedSVD

# Load all datasets
movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings.csv')
tags = pd.read_csv('tags.csv')
links = pd.read_csv('links.csv')

# Explore data
print(movies.info())
print(ratings.info())
print("Unique users:", ratings['userId'].nunique())
print("Unique movies:", ratings['movieId'].nunique())
print("Average ratings per user:", ratings.groupby('userId')['movieId'].count().mean())

# Merge movies with ratings to get movie titles
movie_ratings = pd.merge(ratings, movies, on='movieId')

# Create user-item matrix
user_item_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')

# Normalize ratings by subtracting user mean (centering)
user_mean = user_item_matrix.mean(axis=1)
user_item_matrix_centered = user_item_matrix.sub(user_mean, axis=0)

# Fill NaN values with 0 (meaning no rating)
user_item_matrix_centered = user_item_matrix_centered.fillna(0)

# Calculate cosine similarity between users
user_similarity = cosine_similarity(user_item_matrix_centered)
user_similarity_df = pd.DataFrame(user_similarity, 
                                 index=user_item_matrix_centered.index, 
                                 columns=user_item_matrix_centered.index)

def recommend_movies(user_id, n_similar_users=5, n_recommendations=10):
    """
    Recommend movies based on similar users' preferences
    """
    # Get similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:n_similar_users+1].index
    
    # Get movies rated by similar users but not by our user
    user_movies = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id].notna()].index
    similar_users_movies = user_item_matrix.loc[similar_users].dropna(how='all', axis=1)
    
    # Filter out movies our user has already seen
    recommendations = similar_users_movies.drop(user_movies, axis=1, errors='ignore')
    
    # Calculate average rating from similar users for each movie
    avg_ratings = recommendations.mean(axis=0).sort_values(ascending=False)
    
    # Get top n recommendations with movie titles
    top_recommendations = avg_ratings.head(n_recommendations)
    recommended_movies = movies[movies['movieId'].isin(top_recommendations.index)]
    
    return recommended_movies.merge(pd.DataFrame(top_recommendations, columns=['predicted_rating']), 
                                  left_on='movieId', right_index=True).sort_values('predicted_rating', ascending=False)

def evaluate_precision_at_k(user_id, k=5, test_size=0.2):
    """
    Evaluate precision@k by hiding some ratings and checking if they would be recommended
    """
    # Get user's ratings
    user_ratings = ratings[ratings['userId'] == user_id]
    
    # Split into train and test
    test = user_ratings.sample(frac=test_size)
    train = user_ratings.drop(test.index)
    
    # Create temporary user-item matrix without test ratings
    temp_matrix = user_item_matrix.copy()
    for movie in test['movieId']:
        temp_matrix.loc[user_id, movie] = np.nan
    
    # Recalculate similarities with the temporary matrix
    temp_matrix_centered = temp_matrix.sub(temp_matrix.mean(axis=1), axis=0).fillna(0)
    temp_similarity = cosine_similarity(temp_matrix_centered)
    temp_similarity_df = pd.DataFrame(temp_similarity, 
                                    index=temp_matrix_centered.index, 
                                    columns=temp_matrix_centered.index)
    
    # Get recommendations
    recommendations = recommend_movies(user_id, n_similar_users=5, n_recommendations=k)
    
    # Calculate precision@k
    relevant_items = set(test['movieId'])
    recommended_items = set(recommendations['movieId'])
    true_positives = len(relevant_items.intersection(recommended_items))
    
    precision = true_positives / k
    return precision

def item_based_recommendations(movie_id, n_recommendations=5):
    """
    Item-based collaborative filtering
    """
    # Transpose the user-item matrix to get item-user matrix
    item_user_matrix = user_item_matrix_centered.T
    
    # Calculate item similarities
    item_similarity = cosine_similarity(item_user_matrix)
    item_similarity_df = pd.DataFrame(item_similarity, 
                                    index=item_user_matrix.index, 
                                    columns=item_user_matrix.index)
    
    # Get similar items
    similar_items = item_similarity_df[movie_id].sort_values(ascending=False)[1:n_recommendations+1]
    
    # Return with movie titles
    return movies[movies['movieId'].isin(similar_items.index)].merge(
        pd.DataFrame(similar_items, columns=['similarity']), 
        left_on='movieId', right_index=True).sort_values('similarity', ascending=False)

def svd_recommendations(user_id, n_factors=50, n_recommendations=10):
    """
    Recommendations using matrix factorization
    """
    # Perform SVD
    svd = TruncatedSVD(n_components=n_factors)
    matrix_factors = svd.fit_transform(user_item_matrix_centered)
    
    # Reconstruct the matrix
    reconstructed_matrix = np.dot(matrix_factors, svd.components_)
    reconstructed_df = pd.DataFrame(reconstructed_matrix, 
                                  index=user_item_matrix_centered.index,
                                  columns=user_item_matrix_centered.columns)
    
    # Add back user means
    reconstructed_df = reconstructed_df.add(user_mean, axis=0)
    
    # Get movies not rated by user
    user_rated = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id].notna()].index
    recommendations = reconstructed_df.loc[user_id].drop(user_rated).sort_values(ascending=False)
    
    # Get top recommendations
    top_recommendations = recommendations.head(n_recommendations)
    return movies[movies['movieId'].isin(top_recommendations.index)].merge(
        pd.DataFrame(top_recommendations, columns=['predicted_rating']), 
        left_on='movieId', right_index=True).sort_values('predicted_rating', ascending=False)

# Example usage
user_id = 1

# User-based recommendations
print("User-based recommendations:")
print(recommend_movies(user_id))

# Evaluate precision
print(f"\nPrecision@5: {evaluate_precision_at_k(user_id, k=5)}")

# Item-based recommendations (bonus)
example_movie = 1  # Toy Story
print(f"\nItem-based recommendations for movie {movies[movies['movieId'] == example_movie]['title'].values[0]}:")
print(item_based_recommendations(example_movie))

# SVD recommendations (bonus)
print("\nSVD recommendations:")
print(svd_recommendations(user_id))
