"""
Movie Recommendation System using Neural Collaborative Filtering
Project #3 - Building intelligent recommendation engines
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os
import zipfile
import urllib.request

print("Starting Movie Recommendation System Project...")

# Create results directory
os.makedirs('results', exist_ok=True)

class MovieRecommender:
    def __init__(self):
        self.model = None
        self.history = None
        self.user_embedding = None
        self.movie_embedding = None
        self.user_id_map = {}
        self.movie_id_map = {}
        self.movie_titles = {}
        
    def download_and_load_data(self):
        """Download and load MovieLens dataset"""
        print("Downloading MovieLens dataset...")
        
        # MovieLens 100K dataset URL
        url = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
        filename = "ml-100k.zip"
        
        # Download if not exists
        if not os.path.exists(filename):
            urllib.request.urlretrieve(url, filename)
            print("Download completed!")
        
        # Extract files
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall(".")
        
        # Load ratings data
        ratings_df = pd.read_csv(
            'ml-100k/u.data', 
            sep='\t', 
            names=['user_id', 'movie_id', 'rating', 'timestamp']
        )
        
        # Load movie titles
        movies_df = pd.read_csv(
            'ml-100k/u.item', 
            sep='|', 
            encoding='latin-1',
            names=['movie_id', 'title', 'release_date', 'video_release_date', 
                   'IMDb_URL', 'unknown', 'Action', 'Adventure', 'Animation',
                   'Children', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
                   'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
                   'Thriller', 'War', 'Western']
        )
        
        # Create mappings
        self.movie_titles = dict(zip(movies_df['movie_id'], movies_df['title']))
        
        print(f"Loaded {len(ratings_df)} ratings from {ratings_df['user_id'].nunique()} users")
        print(f"Movies: {ratings_df['movie_id'].nunique()}")
        print(f"Average rating: {ratings_df['rating'].mean():.2f}")
        
        return ratings_df, movies_df
    
    def prepare_data(self, ratings_df):
        """Prepare data for training"""
        print("Preparing data for training...")
        
        # Create user and movie mappings
        unique_users = ratings_df['user_id'].unique()
        unique_movies = ratings_df['movie_id'].unique()
        
        self.user_id_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.movie_id_map = {movie_id: idx for idx, movie_id in enumerate(unique_movies)}
        
        # Map original IDs to sequential indices
        user_indices = ratings_df['user_id'].map(self.user_id_map)
        movie_indices = ratings_df['movie_id'].map(self.movie_id_map)
        ratings = ratings_df['rating'].values
        
        # Split data
        (user_train, user_test, 
         movie_train, movie_test, 
         rating_train, rating_test) = train_test_split(
            user_indices, movie_indices, ratings, 
            test_size=0.2, random_state=42
        )
        
        print(f"Training samples: {len(user_train)}")
        print(f"Test samples: {len(user_test)}")
        
        return (user_train, user_test, movie_train, movie_test, 
                rating_train, rating_test, len(unique_users), len(unique_movies))
    
    def build_model(self, num_users, num_movies, embedding_size=50):
        """Build neural collaborative filtering model"""
        print("Building recommendation model...")
        
        # Input layers
        user_input = keras.layers.Input(shape=(1,), name='user_input')
        movie_input = keras.layers.Input(shape=(1,), name='movie_input')
        
        # Embedding layers
        user_embedding = keras.layers.Embedding(
            num_users, embedding_size, name='user_embedding'
        )(user_input)
        movie_embedding = keras.layers.Embedding(
            num_movies, embedding_size, name='movie_embedding'
        )(movie_input)
        
        # Flatten embeddings
        user_vec = keras.layers.Flatten()(user_embedding)
        movie_vec = keras.layers.Flatten()(movie_embedding)
        
        # Concatenate and add dense layers
        concat = keras.layers.Concatenate()([user_vec, movie_vec])
        
        dense1 = keras.layers.Dense(128, activation='relu')(concat)
        dropout1 = keras.layers.Dropout(0.3)(dense1)
        
        dense2 = keras.layers.Dense(64, activation='relu')(dropout1)
        dropout2 = keras.layers.Dropout(0.3)(dense2)
        
        dense3 = keras.layers.Dense(32, activation='relu')(dropout2)
        
        # Output layer (predict rating 1-5)
        output = keras.layers.Dense(1, activation='linear')(dense3)
        
        model = keras.Model(inputs=[user_input, movie_input], outputs=output)
        
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        return model
    
    def train_model(self, user_train, movie_train, rating_train, user_test, movie_test, rating_test):
        """Train the recommendation model"""
        print("Starting training...")
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)
        ]
        
        self.history = self.model.fit(
            [user_train, movie_train], rating_train,
            epochs=20,
            batch_size=512,
            validation_data=([user_test, movie_test], rating_test),
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
    
    def evaluate_model(self, user_test, movie_test, rating_test):
        """Evaluate model performance"""
        print("Evaluating model...")
        
        test_loss, test_mae = self.model.evaluate(
            [user_test, movie_test], rating_test, verbose=0
        )
        
        # Predictions
        predictions = self.model.predict([user_test, movie_test], verbose=0)
        rmse = np.sqrt(mean_squared_error(rating_test, predictions))
        
        print(f"Test Loss (MSE): {test_loss:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        print(f"Test RMSE: {rmse:.4f}")
        
        return rmse, predictions
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history found!")
            return
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['mae'], label='Training MAE')
        plt.plot(self.history.history['val_mae'], label='Validation MAE')
        plt.title('Model MAE')
        plt.xlabel('Epoch')
        plt.ylabel('MAE')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Training history saved to results/training_history.png")
    
    def get_embeddings(self):
        """Extract user and movie embeddings"""
        user_embedding_layer = self.model.get_layer('user_embedding')
        movie_embedding_layer = self.model.get_layer('movie_embedding')
        
        self.user_embedding = user_embedding_layer.get_weights()[0]
        self.movie_embedding = movie_embedding_layer.get_weights()[0]
        
        return self.user_embedding, self.movie_embedding
    
    def plot_embeddings(self):
        """Plot 2D visualization of embeddings"""
        from sklearn.manifold import TSNE
        
        user_emb, movie_emb = self.get_embeddings()
        
        # Use t-SNE for dimensionality reduction
        tsne = TSNE(n_components=2, random_state=42)
        movie_emb_2d = tsne.fit_transform(movie_emb[:100])  # First 100 movies
        
        plt.figure(figsize=(12, 10))
        plt.scatter(movie_emb_2d[:, 0], movie_emb_2d[:, 1], alpha=0.6)
        
        # Add some movie titles
        for i in range(min(20, len(movie_emb_2d))):
            movie_id = list(self.movie_id_map.keys())[list(self.movie_id_map.values()).index(i)]
            if movie_id in self.movie_titles:
                title = self.movie_titles[movie_id][:20] + "..." if len(self.movie_titles[movie_id]) > 20 else self.movie_titles[movie_id]
                plt.annotate(title, (movie_emb_2d[i, 0], movie_emb_2d[i, 1]), fontsize=8)
        
        plt.title('Movie Embeddings Visualization (t-SNE)')
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        plt.grid(True, alpha=0.3)
        plt.savefig('results/movie_embeddings.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Movie embeddings visualization saved")
    
    def recommend_movies(self, user_id, top_n=10, ratings_df=None):
        """Generate movie recommendations for a user"""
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
        
        # Predict ratings for unrated movies
        recommendations = []
        for movie_id in list(unrated_movies)[:1000]:  # Limit for speed
            if movie_id in self.movie_id_map:
                movie_idx = self.movie_id_map[movie_id]
                predicted_rating = self.model.predict(
                    [np.array([user_idx]), np.array([movie_idx])], verbose=0
                )[0][0]
                
                recommendations.append({
                    'movie_id': movie_id,
                    'title': self.movie_titles.get(movie_id, 'Unknown'),
                    'predicted_rating': predicted_rating
                })
        
        # Sort by predicted rating
        recommendations.sort(key=lambda x: x['predicted_rating'], reverse=True)
        
        # Display top recommendations
        print(f"\nTop {top_n} recommendations for user {user_id}:")
        print("-" * 60)
        for i, rec in enumerate(recommendations[:top_n]):
            print(f"{i+1:2d}. {rec['title'][:40]:40} | Predicted Rating: {rec['predicted_rating']:.2f}")
        
        return recommendations[:top_n]
    
    def save_model(self, filename='recommendation_model.h5'):
        """Save trained model"""
        self.model.save(f'results/{filename}')
        print(f"Model saved as: results/{filename}")

def main():
    """Main function to run the recommendation system project"""
    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM - Neural Collaborative Filtering")
    print("=" * 60)
    
    # Create recommender
    recommender = MovieRecommender()
    
    # Load data
    ratings_df, movies_df = recommender.download_and_load_data()
    
    # Prepare data
    (user_train, user_test, movie_train, movie_test, 
     rating_train, rating_test, num_users, num_movies) = recommender.prepare_data(ratings_df)
    
    # Build model
    model = recommender.build_model(num_users, num_movies)
    model.summary()
    
    # Train model
    recommender.train_model(user_train, movie_train, rating_train, 
                           user_test, movie_test, rating_test)
    
    # Evaluate model
    rmse, predictions = recommender.evaluate_model(user_test, movie_test, rating_test)
    
    # Plot results
    recommender.plot_training_history()
    recommender.plot_embeddings()
    
    # Generate sample recommendations
    sample_user = ratings_df['user_id'].iloc[0]  # First user in dataset
    recommender.recommend_movies(sample_user, top_n=10, ratings_df=ratings_df)
    
    # Save model
    recommender.save_model()
    
    print("=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print(f"Final RMSE: {rmse:.4f}")
    print("Check the 'results' folder for all output files")
    print("=" * 60)

if __name__ == "__main__":
    main()