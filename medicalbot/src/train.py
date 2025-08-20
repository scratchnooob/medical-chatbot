import pandas as pd
import os
import csv
from sklearn.model_selection import train_test_split, KFold
from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np

def create_transformer_qna_model_cv(file_path, n_splits=5):
    """
    Loads, preprocesses data, and prepares data for k-fold cross-validation.

    Args:
        file_path (str): The path to the CSV file.
        n_splits (int): The number of folds for cross-validation.

    Returns:
        tuple: A tuple containing the DataFrame and KFold object.
               Returns (None, None) if an error occurs.
    """
    try:
        # --- Data Loading ---
        # Use engine='python' and on_bad_lines='skip' to handle CSV formatting issues.
        df = pd.read_csv(file_path, engine='python', on_bad_lines='skip')

        # --- Data Preprocessing ---
        # Drop rows with missing 'question' or 'answer'
        df.dropna(subset=['question', 'answer'], inplace=True)
        # Remove duplicate question-answer pairs
        df.drop_duplicates(inplace=True)
        # Reset index to ensure it's clean after dropping rows
        df.reset_index(drop=True, inplace=True)

        if df.empty:
            print("Error: DataFrame is empty after cleaning.")
            return None, None

        # --- Cross-Validation Split ---
        # Initialize KFold for cross-validation
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        print(f"Data loaded and preprocessed for {n_splits}-fold cross-validation.")

        return df, kf

    except FileNotFoundError:
        print(f"Error: The file was not found at {file_path}")
        return None, None
    except Exception as e:
        print(f"An error occurred during data loading and preprocessing: {e}")
        return None, None

def train_and_evaluate_fold(fold_idx, train_df, val_df, model):
    """
    Trains and evaluates the model for a single fold.

    Args:
        fold_idx (int): The index of the current fold.
        train_df (pd.DataFrame): The training data for the current fold.
        val_df (pd.DataFrame): The validation data for the current fold.
        model (SentenceTransformer): The sentence transformer model.

    Returns:
        float: The accuracy for the current fold.
    """
    print(f"\n--- Training and Evaluating Fold {fold_idx+1} ---")

    # Encode training questions for the current fold
    print("Encoding training questions for the current fold...")
    train_questions = train_df['question'].tolist()
    question_embeddings = model.encode(train_questions, convert_to_tensor=True)

    # Evaluate the model on the validation set for the current fold
    print("Evaluating on validation set...")
    correct_predictions = 0
    for index, row in val_df.iterrows():
        question = row['question']
        true_answer = row['answer']

        predicted_answer = find_answer_transformer(question, model, question_embeddings, train_df)

        if predicted_answer == true_answer:
            correct_predictions += 1

    accuracy = (correct_predictions / len(val_df)) * 100
    print(f"Fold {fold_idx+1} Top-1 Accuracy on Validation Set: {accuracy:.2f}%")
    return accuracy


def find_answer_transformer(question, model, question_embeddings, df):
    """
    Finds the most relevant answer using a transformer model.

    Args:
        question (str): The user's question.
        model (SentenceTransformer): The loaded sentence transformer model.
        question_embeddings (torch.Tensor): The tensor of embeddings.
        df (pd.DataFrame): The DataFrame containing the Q&A pairs.

    Returns:
        str: The most semantically similar answer found.
    """
    if model is None or question_embeddings is None or df is None:
        return "Model is not available."

    try:
        # Encode the user's question into a vector
        query_embedding = model.encode(question, convert_to_tensor=True)

        # Compute cosine similarity between the query and all dataset questions
        cosine_scores = util.pytorch_cos_sim(query_embedding, question_embeddings)

        # Find the index of the highest score
        best_match_index = torch.argmax(cosine_scores).item()

        # Retrieve the corresponding answer
        answer = df.iloc[best_match_index]['answer']
        return answer

    except Exception as e:
        return f"An error occurred while finding the answer: {e}"

if __name__ == "__main__":
    csv_file_path = "data/mle_screening_dataset.csv"
    n_splits = 5  # Number of folds for cross-validation

    if not os.path.exists(csv_file_path):
        print(f"Error: '{csv_file_path}' not found.")
    else:
        df, kf = create_transformer_qna_model_cv(csv_file_path, n_splits)

        if df is not None and kf is not None:
            # Load the Sentence Transformer model once
            print("\nLoading Sentence Transformer model for cross-validation...")
            model = SentenceTransformer('all-MiniLM-L6-v2')

            accuracies = []
            # Train and evaluate on each fold
            for fold_idx, (train_index, val_index) in enumerate(kf.split(df)):
                train_df = df.iloc[train_index].reset_index(drop=True)
                val_df = df.iloc[val_index].reset_index(drop=True)

                fold_accuracy = train_and_evaluate_fold(fold_idx, train_df, val_df, model)
                accuracies.append(fold_accuracy)

            print("\n--- Cross-Validation Results ---")
            print(f"Average Top-1 Accuracy across {n_splits} folds: {np.mean(accuracies):.2f}%")
            print(f"Standard deviation of accuracy across {n_splits} folds: {np.std(accuracies):.2f}%")
            print("Cross-validation complete.")

            # Save the trained model
            model_save_path = "qna_model_artifact"
            model.save(model_save_path)
            print(f"\nModel saved as artifact at: {model_save_path}")

            # Save the training data as well, as embeddings are based on it
            train_df.to_csv("data/train_data.csv", index=False)
            print("Training data saved as train_data.csv")

            # Save the embeddings (optional, can be generated from saved model and train_data.csv)
            # But for faster loading, you can save them
            train_questions = train_df['question'].tolist()
            question_embeddings = model.encode(train_questions, convert_to_tensor=True)
            torch.save(question_embeddings, "question_embeddings.pt")
            print("Question embeddings saved as question_embeddings.pt")