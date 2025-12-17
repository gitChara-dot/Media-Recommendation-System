import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
import time
#################################################
#1. READING FILES
#################################################

#Read movies and ratings
movies_path = 'data/movielens/movies.parquet'
ratings_path = 'data/movielens/ratings.parquet'

def load_and_preprocess():
    #Reads the files and gets only the necesary columns
    movies_df = pd.read_parquet(movies_path)[['movieId', 'title', 'genres']]
    ratings_df = pd.read_parquet(ratings_path)[['movieId', 'userId', 'rating']]
    
    #Merges the dataframes
    # The merge is done on the 'movieId' column, which is common in both dataframes.
    merged_df = pd.merge(movies_df, ratings_df, on="movieId", how="left")
    return movies_df, ratings_df, merged_df

# data_processing.py
movies_df, ratings_df, merged_df = load_and_preprocess()

grouped = merged_df.groupby('title')['rating']
avg_ratings = grouped.mean()
count_ratings = grouped.count()

movie_stats = pd.DataFrame({
    'average_rating': avg_ratings,
    'vote_count': count_ratings
})

#Sort movies by avg rating and vote counts
sorted_movies = movie_stats.sort_values(by=['vote_count', 'average_rating'], ascending=[False, False])


####################################
#2. GETTING USER DATA
#####################################
def get_userdata_titles(watched_movies):
    user_watched_titles = watched_movies['title'].tolist()
    return user_watched_titles

def get_userdata_genres(watched_movies):
    user_watched_genres = watched_movies['genres'].tolist()
    return user_watched_genres

def get_userdata_mostgenres(watched_movies):
    genres = watched_movies['genres']
    genres_split = genres.str.split('|').explode()
    genre_counts = genres_split.value_counts()
    return genre_counts

#Example user data
top_movies = merged_df[merged_df['title'].isin(sorted_movies.head(10).index)][['title', 'genres']].drop_duplicates()
user_data = top_movies
#print(top_movies)

#Saving the user data on variables for later use
user_watched_titles = get_userdata_titles(user_data)
user_watched_genres = get_userdata_genres(user_data)
user_mostgenres = get_userdata_mostgenres(user_data)

#Get each individual genres from the user and returns a set
def get_userdata_unique_genres(user_watched_genres):
    unique_genres = set()
    for genres in user_watched_genres:
        for genre in genres.split('|'):
            unique_genres.add(genre)
    return unique_genres
unique_genres = get_userdata_unique_genres(user_watched_genres)

#Create the set of movies to be recommended
filtered_movies = sorted_movies.head(1000).index
filtered_movies = movies_df[movies_df['title'].isin(filtered_movies)][['title', 'genres']].drop_duplicates()

##########################################
#3. COSINE SIMILARITY
###########################################

#Create the matrix of genres (matching genres) for each movie in "movies"
def get_genre_matrix(unique_genres, movies):

    genre_matrix = []

    for movie_genres in movies['genres']:
        genre_row = []
        for genre in unique_genres:
            genre_row.append(1 if genre in movie_genres.split('|') else 0)
        genre_matrix.append(genre_row)

    matrix_columns = sorted(unique_genres)

    genre_matrix_df = pd.DataFrame(genre_matrix, columns=matrix_columns, index=movies['title'])
    
    #Converting to sparse matrix to optimize and save memory
    sparse_matrix = csr_matrix(genre_matrix_df.values)

    return sparse_matrix


def get_cosine_similarity(genre_matrix_df, cache_name):
    #Ensure that the directory exists
    cache_dir = 'data/cosine_similarities'
    os.makedirs(cache_dir, exist_ok=True)

    #Full path
    cache_file = os.path.join(cache_dir, f'{cache_name}_cosine_similarity.pkl')

    #Check if the cache file exists and is not corrupted
    if os.path.exists(cache_file):
        try:
            #If everything is okay, it loads it
            with open(cache_file, 'rb') as f:
                cosine_sim = pickle.load(f)
            print("Loaded cosine similarity from file.")
        except (pickle.UnpicklingError, EOFError):
            print("Cache file is corrupted or mismatched. Recalculating...")
            cosine_sim = cosine_similarity(genre_matrix_df)
            with open(cache_file, 'wb') as f:
                pickle.dump(cosine_sim, f)
    else:
        #If the file doesnt exists yet, create it
        cosine_sim = cosine_similarity(genre_matrix_df)
        with open(cache_file, 'wb') as f:
            pickle.dump(cosine_sim, f)
        print("Calculated and saved cosine similarity to file.")
   
    return cosine_sim

#Binary matrix and cosine similarity of top 1000 movies 
top_matrix = get_genre_matrix(unique_genres, filtered_movies)
top_cosine_sim = get_cosine_similarity(top_matrix, 'top_movies')
top_cosine_sim_df = pd.DataFrame(top_cosine_sim, index=filtered_movies['title'], columns=filtered_movies['title'])

#Binary matrix and cosine similarity of the user's watched movies
user_matrix = get_genre_matrix(unique_genres, user_data)
user_cosine_sim = get_cosine_similarity(user_matrix, 'user_data')
user_cosine_sim_df = pd.DataFrame(user_cosine_sim, index=user_data['title'], columns=user_data['genres'])

user_mean = user_cosine_sim_df.mean(axis=1)


# Filter out watched movies and delete duplicates
filtered_movies = filtered_movies[~filtered_movies['title'].isin(user_watched_titles)]
filtered_movies = filtered_movies.drop_duplicates(subset='title')


#################################################
#4.RECOMMENDATION LOGIC 
#4.1 CONTENT-BASED FILTERING SYSTEM
#################################################

#Calculate the average similarity score of the movies with all the movies the user watched
def get_average_similarity_score(top_cosine_sim_df, filtered_movies, user_watched_titles):

    #print(user_watched_titles)
    #print(filtered_movies['title'].tolist())

    
    top_cosine_sim_df = top_cosine_sim_df.loc[~top_cosine_sim_df.index.duplicated(), ~top_cosine_sim_df.columns.duplicated()]
    avg_similarity_scores = {}
    for movie in filtered_movies['title']:
        
        similarity_mean = top_cosine_sim_df.loc[user_watched_titles, movie].mean()
       
        avg_similarity_scores[movie] = similarity_mean

    return avg_similarity_scores

#Adjusts the similarity score based on ratings and vote counts
def get_adjusted_sim_scores(avg_similarity_scores):
    #Prepares a Dataframe to get the ratings and vote counts of the movies
    normalized_ratings_df = movie_stats.copy()
    normalized_ratings_df = normalized_ratings_df.sort_values(by=['vote_count', 'average_rating'], ascending=[False, False])
    normalized_ratings_df = normalized_ratings_df.head(1000)
    
    #Normalize the vectors of the ratings
    normalized_ratings_df['average_rating'] = (normalized_ratings_df['average_rating']  / 5)
    
    normalized_ratings_df['vote_count'] = (normalized_ratings_df['vote_count'] - normalized_ratings_df['vote_count'].min()) / (
        normalized_ratings_df['vote_count'].max() - normalized_ratings_df['vote_count'].min()
    )

    #Creates a matrix to contain the movie name and its similarity score
    adjusted_sim_scores = {}

    for movie in avg_similarity_scores:
        if movie in normalized_ratings_df.index:
            #Getting the movie name with its rating and vote count
            normalized_rating = normalized_ratings_df.loc[movie, 'average_rating']
            normalized_vote_count = normalized_ratings_df.loc[movie, 'vote_count']
            
            #print(f"Movie: {movie}, Original Score: {avg_similarity_scores[movie]}")
            
            #Gets the adjusted score of the movie using ratings and votes
            adjusted_score = avg_similarity_scores[movie] * (normalized_rating * 0.7 + normalized_vote_count * 0.3)
            #print("Adjusted Score:", adjusted_score)
        else:
            #If the movie doesnt exist in the ratings dataframe, it gets the original score
            adjusted_score = avg_similarity_scores[movie]
        adjusted_sim_scores[movie] = adjusted_score
    return adjusted_sim_scores


ratings_peruser = ratings_df.groupby('userId').size()
active_users = ratings_peruser[ratings_peruser >= 20].index
user_item_matrix = ratings_df[ratings_df['userId'].isin(active_users)].pivot(index='userId', columns='movieId', values='rating').fillna(0)



########################################
#Get the avg similarity on a variable
avg_similarity = get_average_similarity_score(top_cosine_sim_df, filtered_movies, user_watched_titles)

#Sort the avg similarity is descending order
adjusted_similar_movies = get_adjusted_sim_scores(avg_similarity)
adjusted_similar_movies = sorted(adjusted_similar_movies.items(), key=lambda x: x[1], reverse=True)

#Print the top 10 most similar movies to the user
print(adjusted_similar_movies[:10])