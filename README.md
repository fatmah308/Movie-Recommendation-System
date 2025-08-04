# 🎬 Movie Recommendation System (Collaborative Filtering)

This project implements a **Movie Recommendation System** using **Collaborative Filtering** techniques on the popular **MovieLens** dataset. It includes:

- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Matrix Factorization using Truncated SVD
- Precision@K Evaluation Metric

---

## 📁 Dataset Used

The system is built using the **MovieLens 100k** dataset, which includes:

- `movies.csv` - movie details
- `ratings.csv` - user ratings
- `tags.csv` - user-assigned tags (not used in core logic)
- `links.csv` - links to external sources (not used in core logic)

You can download the dataset from [MovieLens Website](https://grouplens.org/datasets/movielens/).

---

## ⚙️ Requirements

Install the following Python packages:

```bash
pip install pandas numpy scikit-learn

##🚀 Features & Workflow
🔍 1. Data Exploration
Overview of users, movies, and rating distribution.
Merge movie titles with rating data.

🧑‍🤝‍🧑 2. User-Based Collaborative Filtering
Construct user-item matrix.
Normalize ratings (mean centering).
Compute cosine similarity between users.
Recommend movies liked by similar users.

🧪 3. Evaluation: Precision@K
Hide a percentage of ratings.
Generate recommendations.
Measure how many hidden ratings appear in recommendations.

🎞️ 4. Item-Based Collaborative Filtering (Bonus)
Transpose user-item matrix to item-user.
Recommend movies similar to a selected one.

🔢 5. Matrix Factorization using Truncated SVD (Bonus)
Decompose the matrix using Truncated SVD.
Reconstruct the matrix and recommend unrated movies.

##📝 License
This project is for educational purposes and is licensed under the MIT License.
