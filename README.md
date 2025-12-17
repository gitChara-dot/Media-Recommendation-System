Movie Recommendation System (MediaRS)

This project implements a content-based recommendation engine using the MovieLens dataset. The system identifies genre patterns from a user's watch history to suggest similar titles, adjusting results based on both cinematic quality and historical popularity.

Technical Requirements:
The execution environment requires Python along with pandas, scikit-learn, scipy, and pyarrow libraries. Input data must be provided in parquet format within the data/movielens/ directory as movies.parquet and ratings.parquet.

Processing Logic:
The script begins by loading data and stripping non-essential columns. It extracts the user profile by analyzing the genres of previously watched movies. It then generates a sparse matrix to optimize memory usage and calculates cosine similarity between the genre vectors of available movies and the user profile.

Optimization and Ranking:
To avoid redundant calculations in future executions, the system includes a cache manager that saves similarity matrices into serialized pickle files. The final ranking of movies does not rely solely on thematic similarity; a weighting formula is applied where seventy percent of the weight is based on average rating and thirty percent on vote volume. This ensures recommendations are both relevant and community-validated.

Execution Flow:
Running mediars.py processes the history, filters out already watched movies to prevent duplicates, and outputs the ten titles with the highest adjusted scores to the console. The architecture allows for scaling the analysis by increasing the filtered movie limit, currently set to the one thousand most popular titles to maintain computational speed.
