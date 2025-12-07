Evaluating a Fine-Tuned Language Model (LLM)
Assignment 8 – AI & Machine Learning
Introduction

In this assignment, I evaluated the performance of my fine-tuned DistilBERT LoRA model from Assignment 7.
The goal was to measure how well the model performs on sentiment classification using the IMDB dataset and to analyze the results using detailed classification metrics.
This included calculating Accuracy, Precision (Macro), Recall (Macro), F1-Score (Macro), generating a normalized confusion matrix, and performing error analysis on misclassified examples.

For this evaluation, I used the fine-tuned model:

distilbert-base-uncased + LoRA adapters

This assignment focuses on understanding how well the model performs—not just in general—but specifically across classes, and why some predictions fail.

Environment Setup

I completed all evaluation steps inside Anaconda using Jupyter Notebook, running the model, metrics calculations, and visualizations in the same environment as Assignment 7.

Libraries I Used

transformers

datasets

peft

torch

scikit-learn

matplotlib

numpy

Versions

Library ---- Version
Python --- 3.12
transformers --- (my installed version)
datasets --- (my installed version)
peft --- (my installed version)
torch --- (my installed version)
scikit-learn --- (my installed version)
matplotlib --- (my installed version)
numpy --- (my installed version)

Steps I Performed

Imported all required libraries.
I loaded all the libraries needed for model loading, dataset preparation, evaluation metrics, visualization, and LoRA support.

Loaded my fine-tuned model from Assignment 7.
I loaded my DistilBERT model with LoRA adapters using PeftModel.from_pretrained(), moved it to my device (CPU or GPU), and set it to evaluation mode.

Loaded the IMDB test dataset.
I loaded only the test split because the model had already been trained; this split is used to calculate performance metrics.

Tokenized and formatted the data.
I applied tokenization (padding, truncation, and max_length settings) and converted the dataset into PyTorch-ready tensors.

Generated predictions using the fine-tuned model.
I passed batches of encoded reviews through the model to obtain predicted sentiment labels.

Calculated key evaluation metrics.
I computed Accuracy, Precision (Macro-averaged), Recall (Macro-averaged), and F1-Score (Macro-averaged) using precision_recall_fscore_support from scikit-learn.

Created a normalized confusion matrix.
I plotted a confusion matrix where each row sums to 1, allowing me to see the percentage of correct and incorrect predictions for each class.

Performed error analysis.
I identified the worst-performing class based on F1-score and examined two misclassified examples to understand why the model got them wrong—usually due to mixed, subtle, or ambiguous language.

Wrote a metric justification.
I explained why Macro-F1 is a better primary metric than Accuracy for sentiment classification, especially when classes may not be perfectly balanced.

My Observations and Insights

The model performed well overall, showing strong numerical results across Accuracy and F1-Score.

The confusion matrix helped reveal where the model tends to make mistakes, particularly when a review contains mixed or polite language.

The Negative class was slightly more difficult for the model, often due to subtle or less direct negative expressions.

Using Macro-F1 gave a more balanced picture of the model’s performance across both sentiment classes, preventing misleading results that can happen when relying only on Accuracy.