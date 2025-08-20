Medical Question-Answering System
I haven't used AI to solve this problem

medical question-answering system that uses a transformer-based model to find the most relevant answers to user queries from a given dataset.

Approach
The core of this solution is a semantic search system. Instead of relying on keywords, this approach focuses on understanding the meaning behind a user's question and finding the question in our dataset that is most similar in meaning.

the other approach that could be used in NLU based approach by using popular frameworks like RASA NLU or Snips NLU, but I didn't choose to use them as they are complex to setup on my environment.

Data Preprocessing: The provided CSV data is loaded, cleaned by removing any rows with missing information, and cleared of duplicate entries. The dataset is then split into a training set (80%) and a testing set (20%) to allow for model evaluation.

Sentence Embeddings: We use the sentence-transformers library with the all-MiniLM-L6-v2 model. This is a lightweight but powerful model that converts text into high-dimensional vectors (embeddings). These embeddings capture the semantic meaning of the sentences.

Model "Training": In this context, "training" refers to the one-time process of encoding all questions from our training dataset into embeddings. These embeddings are then stored in storage and memory for quick comparison.

Answering Queries: When a user asks a question, it is also converted into an embedding. We then use Cosine Similarity to compare the user's question embedding to all the pre-computed embeddings from our dataset. The answer corresponding to the dataset question with the highest similarity score is returned as the result.


Assumptions
Sufficient Data: I have  ignored data quality issues. It's also assumed that the provided dataset contains a comprehensive set of questions and that user queries will likely have a semantically similar counterpart within this data.

Static Knowledge Base: The model's knowledge is limited to the provided CSV file. It cannot answer questions about topics not present in the data.

Answer Quality: The model assumes that the answers in the dataset are accurate and well-formed.

Model Performance
The model's performance is evaluated using Top-1 Accuracy on the K-fold cross validation with 5 folds. we got an average 61% average accuracy, with a std dev of 6% and max accuracy of 74%

Metric: Top-1 Accuracy measures how often the answer with the highest similarity score is the correct one. For a Q&A system, this is a direct and effective measure of its utility—users expect the very first result to be the correct one.

Strengths:

Semantic Understanding: The model excels at understanding the user's intent even if the phrasing is different from the questions in the dataset (e.g., "What causes vision loss?" vs. "What is Glaucoma?").

Fast Inference: Once the initial embeddings are created, finding the best answer is extremely fast, making it suitable for real-time applications.

No Fine-Tuning Required: The pre-trained model is highly effective out-of-the-box, saving significant development time.

Weaknesses:

Limited Knowledge: The model can't synthesize new answers or reason about information not present in the dataset.

Sensitivity to Out-of-Domain Questions: If a user asks a question that is semantically distant from all questions in the dataset, the model will still return the "closest" match, which may be completely irrelevant. a scoring check can be performed to exclude the questions that are out of context due to weaker score

Potential Improvements
Fine-Tuning: For even better performance, the transformer model could be fine-tuned on a larger, domain-specific dataset of medical questions and answers.

NLU/Intent based approach: we can use intent based approach like RASA NLU that can use intent extraction to classify questions to a label and these models work well in production

LLM approach: we can check RAG based approach as well using  an LLM (open source or SaaS)

Hybrid Approach: Combine the current semantic search with a traditional keyword-based search (like TF-IDF) to improve performance on queries that contain very specific medical terminology.

Confidence Threshold: Implement a similarity score threshold. If no answer is found above this threshold, the model could respond with "I'm sorry, I don't have information on that topic," instead of returning a poor match.

Data Augmentation: Data has multiple issues, there are multiple questions and multiple answers repeating which create a one to many and many to many relationships and that can cause confusion for the model