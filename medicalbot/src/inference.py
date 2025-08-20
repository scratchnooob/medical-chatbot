import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch
import os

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
    # Define paths to saved artifacts
    model_save_path = "qna_model_artifact"
    train_data_path = "train_data.csv"
    embeddings_path = "question_embeddings.pt"

    # Check if artifacts exist
    if not os.path.exists(model_save_path):
        print(f"Error: Model artifact not found at {model_save_path}")
    elif not os.path.exists(train_data_path):
        print(f"Error: Training data not found at {train_data_path}")
    elif not os.path.exists(embeddings_path):
        print(f"Error: Question embeddings not found at {embeddings_path}")
    else:
        try:
            # Load the saved model, embeddings, and training data
            print("Loading saved model and artifacts...")
            qna_model = SentenceTransformer(model_save_path)
            qna_embeddings = torch.load(embeddings_path)
            train_data = pd.read_csv(train_data_path)
            print("Artifacts loaded successfully!")

            print("\n--- Example Q&A Interactions ---")
            example_questions = [
                "What are the symptoms of Glaucoma?",
                "How is Diabetic Neuropathy diagnosed?",
                "What is open-angle glaucoma?"
            ]

            for q in example_questions:
                print(f"\nQuestion: {q}")
                answer = find_answer_transformer(q, qna_model, qna_embeddings, train_data)
                print(f"Answer: {answer}")

        except Exception as e:
            print(f"An error occurred while loading artifacts or performing inference: {e}")