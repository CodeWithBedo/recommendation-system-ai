"""
Quick Training for Movie Recommendation System
"""

from movie_recommender import MovieRecommender

def quick_train():
    print("Quick training for recommendation system...")
    
    recommender = MovieRecommender()
    ratings_df, movies_df = recommender.download_and_load_data()
    
    # Prepare data
    (user_train, user_test, movie_train, movie_test, 
     rating_train, rating_test, num_users, num_movies) = recommender.prepare_data(ratings_df)
    
    # Build and train quickly
    recommender.build_model(num_users, num_movies, embedding_size=32)
    recommender.model.fit(
        [user_train, movie_train], rating_train,
        epochs=10,
        batch_size=256,
        validation_data=([user_test, movie_test], rating_test),
        verbose=1
    )
    
    # Quick evaluation
    rmse, predictions = recommender.evaluate_model(user_test, movie_test, rating_test)
    
    recommender.save_model('quick_recommendation_model.h5')
    return recommender

if __name__ == "__main__":
    quick_train()