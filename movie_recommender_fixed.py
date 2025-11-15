"""
Fixed Version - Movie Recommendation System
"""

# Copy the entire code from movie_recommender.py but replace the recommend_movies function with this:

def recommend_movies(self, user_id, top_n=10, ratings_df=None, max_predictions=100):
    """Generate movie recommendations for a user - FIXED VERSION"""
    if user_id not in self.user_id_map:
        print(f"User {user_id} not found in training data")
        return
    
    user_idx = self.user_id_map[user_id]
    
    # Get movies the user hasn't rated
    if ratings_df is not None:
        rated_movies = set(ratings_df[ratings_df['user_id'] == user_id]['movie_id'])
        all_movies = set(self.movie_id_map.keys())
        unrated_movies = all_movies - rated_movies
    else:
        unrated_movies = set(self.movie_id_map.keys())
    
    # Limit predictions for speed
    unrated_movies_list = list(unrated_movies)[:max_predictions]
    
    # Predict ratings for unrated movies
    recommendations = []
    user_indices = np.array([user_idx] * len(unrated_movies_list))
    movie_indices = np.array([self.movie_id_map[movie_id] for movie_id in unrated_movies_list])
    
    # Batch prediction (much faster)
    predicted_ratings = self.model.predict(
        [user_indices, movie_indices], verbose=0
    ).flatten()
    
    for i, movie_id in enumerate(unrated_movies_list):
        recommendations.append({
            'movie_id': movie_id,
            'title': self.movie_titles.get(movie_id, 'Unknown'),
            'predicted_rating': predicted_ratings[i]
        })
    
    # Sort by predicted rating
    recommendations.sort(key=lambda x: x['predicted_rating'], reverse=True)
    
    # Display top recommendations
    print(f"\nTop {top_n} recommendations for user {user_id}:")
    print("-" * 60)
    for i, rec in enumerate(recommendations[:top_n]):
        print(f"{i+1:2d}. {rec['title'][:40]:40} | Predicted Rating: {rec['predicted_rating']:.2f}")
    
    return recommendations[:top_n]