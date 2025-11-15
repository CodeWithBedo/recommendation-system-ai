# Movie Recommendation System

A neural collaborative filtering system for movie recommendations using the MovieLens dataset.

## Project Overview

This project implements a recommendation system using neural networks to predict user ratings and suggest movies. It uses embedding layers to learn user and movie representations.

## Features

- Neural collaborative filtering with embedding layers
- MovieLens 100K dataset (100,000+ ratings)
- User and movie embedding visualization
- Personalized movie recommendations
- Model evaluation with RMSE and MAE

## Expected Results

- RMSE: 0.85-0.90
- MAE: 0.65-0.70
- Dataset: 100,000 ratings from 1,000 users on 1,700 movies

## Usage

```bash
# Full training
python movie_recommender.py

# Quick training
python train_recommender.py